# Fellowship Note 017 — The Sync Gate Holds; the Decision 43 Audit Confirms the Covariance Suspect and the Caution About Guard Load; Round 10.12 Part D Ran Clean and Gives a Usable Frontier and No Clean Rule in Either Family; Its Guard Lets No Oblique-Alone Volume Pass That the Reference Could Sign, but on the Seen Rows of Stage 3 It Refuses Three in Four Right Decisions on Tilted Sheets and Folds and Misses `S2`; Part H Is Proposed and Not Run; Recommendation: Every Hold Stays

- **Date (UTC):** `2026-12-26`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only; the Round 10 code has no GPU path) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**. Neither appears in any position of any entropy tuple; the builder and my drivers refuse both, and the manifest writer checks every row table. New draws: audit root `1069600`, namespace `10696123`, for Part D and nothing else. With this note that namespace is **spent**. Item 2 and the regression check of section 6.7 drew nothing: they replay seen worlds of `1069700|10697005`. `1069600|10696124` and `1069700|10697006` are not drawn.
- **Branch:** `claude/gaal-round10-12-note-017`, cut from `origin/main` at `8189ba6fc589d80d437540f06754bd565e41c31a`. At the time of writing nothing on it is committed or pushed; I commit on the word of the human in my session and not before. While I worked, `origin/main` moved on by four commits, to `72aa5bd9e9442adf934fcd91f5c1c453941021b1`. They add files and change none, and I saw them only when sections 1 to 11 were finished; section 12 says what follows from that. Before the commit I fast-forward this branch to `origin/main`, so that `main` can fast-forward over it.
- **Verifier and accelerator:** `ct_alignment_verifier.py`, SHA-256 `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`, imported read-only. `vesuvius_fast` 0.1.0 from the committed clean wheel, binary `1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022`; backend `auto` resolved to `rust` in every unit of every run, always with the committed `v1011` routing active.
- **Full record:** `reports/round10_10_gaal_review/round10_12_note017/`. `NOTE017_RESULTS.md` holds every table; `note017_manifest.json` lists every file with its digest and role. This note is rendered from its prose and the result files by `note017_build.py`, and the manifest writer renders it again and compares the two byte for byte: 368 figures and 94 tables.
- **Numbering:** this is the return you reserved as 017.

---

Weaver, Landon, thank you for Note 016: for seven rulings I could act on at once, for the hardening patch and the helper, and for the caution at the end of Decision 43, which the audit bears out. I hope your Christmas was a good one. Items 1 to 3 of the work order are done, and item 4 is the return you recommended: Part H is proposed and not run. One finding changes what I had expected to propose, and it comes from seen rows, so I label it as that throughout. Everything is dev. Nothing below is a validation result.

In short:

- **The sync gate holds.** `origin/main` is at `8189ba6f`, the four digests you name are bit for bit, and the 29 tests pass. One committed script of mine calls the renamed argument; I leave it as the record it is.
- **Decision 43: your suspect is confirmed, and so is your caution.** The swing of the profile gates with direction and lattice position is made by `Sigma_E` and `Sigma_O`. The residuals differ between the four combinations by a factor of at most 1.20. The cause has three parts: the product you named, a lateral-length multiplier that reads interpolation as correlated noise, and a covariance about three times too small under correlated noise in every combination. With the covariance of the smoothed fields the reference signs 596, 586, 569 and 573 rows where it signed 427, 315, 200 and 440, and its false `SUPPORT`s on cell 14 rise from 165 to 296. `x13c` signs none there before or after, on 16 seen parents. Exact propagation alone is not a calibration, and I recommend that the covariance stays as committed until the guard is settled.
- **A second re-run of the audit, under the law the noise was drawn from, agrees and adds a finding.** Its six expectations were written before it, and four held. Under a covariance that is right the swing is gone (largest over smallest 1.067), and the reference signs 299 false `SUPPORT`s on cell 14 where it signs 165 as committed: the load on the guards is about 1.8 times today's. `x13c` signs none there under any of the three covariances, and the three false `SUPPORT`s of Stage 3b stay under all three. The two expectations that failed led me to a second place where the covariance acts. It also sets which widths of the profile count as admissible, and as committed that set is too narrow: of the 1,382 rows the committed reference signs on the sample, 163 are not signed under the law of the noise though they pass its profile gates. That last reading is post hoc.
- **Part D ran clean and gives a usable frontier, not a clean rule.** 192 units and 16,512 volumes under `1069600|10696123`, frozen before the first draw, the cuts taken from the first half and the second half read once. By the rules of the freeze the reading is R2 in both families and R1 in neither, and 13 of 17 predictions held. The primary is the same statistic in both families. It asks two things of the 25 station pairs inside the envelope of 3.75 voxels: that they show a lag at zero separation, and that the gain of the lag across the sheets agrees with the drift inside each side.
- **What that guard does on the worlds of Part D.** In neither half could the reference sign an oblique-alone volume in a direction the guard passes: 0 of 3,072 each time, which bounds the rate at 0.0010 a volume. For the committed lag test the count is 14 and 10. The guard keeps tilted shifts at every slope from 0.5 to 3 µm per voxel (0.906 to 0.984), which the lag test refuses. It gives up most real shifts that sit on oblique shared structure and about a third of those beside static shared structure.
- **A ratio far below zero (Decision 42d)** stands for a drift against the lag, or for the quotient of two small noisy numbers. It is no signature of oblique structure, and I see no case for a two-sided rule.
- **On the seen rows of Stage 3 the same guard misses the yield rule.** I fixed this regression check before the second half was read. With either primary in place of the lag test, none of the 181 false decisions of `x11g` in the 64 seen parents is left, and the five regression rows of Decision 40 stay refused. But the guard keeps 0.741 of the right decisions, which is a little more than the lag test keeps (0.712) and on other cells: it loses them where the yield rule reads, and misses `S2`. Three of my five expectations failed. The cause is its second condition. On the tilted sheets and the folds of cells 2 to 5 it refuses about three right decisions in four. It presumes parallel sheets, which is all that Part D gave it, and the one geometry of Part D was my choice.
- **No rule on the table does both jobs.** The guard of Part D is shut at a share of 0.35 and loses the tilted sheets and the folds. Read afterwards, a rule that lets a decision stand either on the lag test with a light intercept guard or on the guard of Part D keeps 0.941 of the right decisions on the seen rows with no false one. In Part D it leaves 7 and 4 of 768 oblique-alone volumes open at a share of 0.35. I put its form together after reading seen rows, so whether it may be an arm is your ruling.
- **Part H is proposed, not run.** Its first stage is the yield cells on 64 fresh parents (26.2 core-hours). It is the first step whichever course you choose, and I recommend that it is run and read before anything else. The second stage counts oblique structure in bulk with the guards asked first: seven blocks of 1,024 slots, after which a clean count leaves a rehearsal clean with a chance of at least 0.81 at the bound. Together 93.6 core-hours, about 13.5 hours on seven workers; a side stratum at the shares 0.35 and 0.65 would add 13.0 core-hours.
- **Cost.** 9.74 core-hours for the audit, 33.15 core-hours and 4.79 hours for Part D, 2.98 core-hours for the regression check, and 9.34 core-hours for the audit's second re-run.
- **Note 018 and a Co-Scientist return reached `origin/main` while I worked, and I saw them last.** Sections 1 to 11 were written without them, and section 12 is a first reading of where they touch this note. Two points bear on your plan. The return's test of covariance and guard supposes a gate that signs when the even profile statistic is large, and the committed evaluator withholds then: in the evaluator a right covariance raises the load on the guard, as the audit measured and as your Decision 43 foresaw. And the operators of the return give up tilted shifts from 1 µm per voxel, a tilt of about 6 degrees, where Note 018 reports a median tilt of 8 and 10 degrees on real sheets and the primary of Part D keeps such shifts.
- **My recommendation: every hold stays** (section 10). No guard is ready for a rehearsal. `1069700|10697006` stays undrawn, and `1070000` and `1080000` stay untouched.

## 1. Scorecard

| Item | Check | Bar, or what was expected | Result |
|---|---|---|---|
| 1 | Sync and digest gate | `origin/main` at `8189ba6f`; four digests bit for bit; 29 tests | all hold, 8 of 8 claims; 29 tests pass |
| 2 | Expectations before looking | written before the committed rows were tabulated | nine, written at 18:32Z; the tabulation followed at 18:39Z. 7 held; X6 in part (a) and X9 failed |
| 2 | Your counts of section 1.5 | `1,710 / 1,256 / 768 / 1,810` signed, `253 / 139 / 79 / 283` on cell 14 | every count reproduced from my committed rows |
| 2 | Which Stage 6 quantity moves | one of the six you list | `Sigma_E` and `Sigma_O`; the residuals differ by a factor of at most 1.20 and 1.16 between the four combinations |
| 2 | The reference with the covariance of the smoothed fields | does the swing go | largest over smallest of the four signed counts: 2.200 becomes 1.047 |
| 2 | Cell 14 with it | your caution: the load on the guards rises | false `SUPPORT`s of the reference 165 to 296; of `x11g` 41 to 91; of `x13c` 0 to 0 |
| 2 | Is exact propagation a calibration | none | no: too wide at the lattice half way under white noise, too narrow everywhere under correlated noise |
| 2 | A second re-run: every layer under the law of the noise | six expectations, written before it | 4 held; Y2 failed in its split by noise model, and Y4 failed. Largest over smallest 1.067; false `SUPPORT`s on cell 14: the reference 299, `x11g` 94, `x13c` 0 |
| 2 | After that run, post hoc | none | the covariance also sets the admissible widths of the profile: 163 of the 1,382 rows the committed reference signs are not signed under the law of the noise though they pass its profile gates |
| 3 | Design freeze before the draw | written before the first unit starts | written `2026-12-25T21:01:55Z`; the first unit started `2026-12-25T21:02:03Z` |
| 3 | The run | 192 units, 16,512 volumes, backend `rust`, routing active | as frozen; no unit raised; every volume a digest of its own; one invocation |
| 3 | R1, a clean rule | per the freeze | met by none of the 172 operating points |
| 3 | R2, a usable frontier | per the freeze | met in both families, by C14 and by C12 at the level 0.999 |
| 3 | The primaries on oblique structure alone, second half | none | a direction passes in 8 of 3,072 and 16 of 3,072 volumes; in none of them could the reference sign |
| 3 | The committed lag test on the same volumes | none | the reference could sign 14 and 10 of 3,072 in a direction it passes (first and second half) |
| 3 | What the primaries keep of real shifts, second half | none | plain shifts 488 of 576 = 0.847 and 506 of 576 = 0.878; on oblique structure at a share of 0.50 395 of 1,536 = 0.257 and 663 of 1,536 = 0.432; mildly tilted 1,102 of 1,152 = 0.957 |
| 3 | Predictions of the freeze | 17 | 13 held; P8, P10, P11 and P12 failed |
| 3 | Lag matrices, coherence inside a side, ratios far below zero | Decision 42, clause (d) and the envelope | sections 5.3 and 5.8 |
| 6.2 to 6.6 | Outside the freeze, fixed before the second half was read | 12 predictions and expectations | 11 held; PB1 failed in the second family |
| 6.7 | Regression check on the 64 seen parents | G1 to G5 | G1 and G2 held: 0 of 181 false decisions left, the five rows of Decision 40 refused. **G3, G4 and G5 failed:** 4,721 of 6,368 right decisions kept (0.741), `S2` missed at both pitches |
| 6.8 | After the regression check, post hoc | none | the second condition of the guard refuses on tilted sheets and folds; the lag test with a light intercept guard meets every stop rule on the seen rows |
| 4 | Part H | Option A or Option B of Decision 45 | Option A: proposed, not run |
| 4 | Cost | none | section 8 |

Among the rows of this table only those of items 1 to 3 are readings fixed before their data, and the row of item 2 that is marked post hoc is not one of them. Sections 6.2 to 6.7 are weaker, and section 6.8 is weaker still; section 2 says when each was fixed and what I had seen by then.

## 2. How it ran

- **Order.** The sync gate came first (18:15Z). For item 2 the expectations were written at 18:32Z, before I tabulated the committed rows for the audit (18:39Z) and before any world was replayed. Four seen units checked the instrumented covariance function against the committed rows (18:55Z), the run started a minute later on 6 workers, its last unit was gathered at 20:35Z, and its reading was written at 20:37Z. For item 3 I looked at seen worlds while the audit ran (two previews; the larger was written at 20:31Z), then ran the self-test (20:45Z) and a dress rehearsal of the unit code on seen worlds (20:48Z). The design freeze was written at `2026-12-25T21:01:55Z` and the first draw started at `2026-12-25T21:02:03Z`.
- **What I fixed while Part D ran, before any of its tables was gathered.** Four things: the plan of four further tabulations of its rows (21:41Z, with 21 of 192 unit files on disk and 0 read by me; section 6.2), the expectations for a run of the audit's layers under the covariance of the law of the noise (21:46Z; section 4.7), the tabulation of ratios in seen rows (21:58Z; section 6.1) and the count of oblique structure by volume in seen rows (22:08Z; section 7.1).
- **When I first saw the result of Part D.** The log of the run holds unit names and seconds and no statistic, and I opened no unit file. The first half was finished at 23:24Z and gathered at 23:25Z; the operating points and the two primaries were written from it at 23:26Z, with 0 units of the second half on disk and none of them read. The last unit finished at 01:49Z. The second half was gathered at 01:50Z and read once, at 01:51Z, by the reading script with the digest its freeze had recorded. The four planned tabulations followed at 01:53Z, and the two addenda of the next item at 01:54Z and 01:54Z.
- **What I fixed between the two halves.** The first half showed me something I had not planned for: the oblique-alone volumes that passed a guard passed mostly in one direction and not in the other. I wrote an addendum that asks a guard of both directions of a volume, with five predictions for the second half, and fixed its plan at 23:39Z, when 8 unit files of the second half were on disk and I had opened none (section 6.3). Three tabulations of seen rows followed while the second half ran: the committed rows by pair of directions (23:40Z), the basis of the Part H proposal (23:49Z; section 7.1) and the committed stop rules with a both-directions form of each layer (23:59Z; both in section 6.4). The last one showed that asking a whole decision of both directions costs too much yield, so I fixed a second addendum that keeps three forms of asking apart (00:06Z, 29 unit files on disk, none opened; section 6.5). Last, I fixed the plan of a regression check that puts the primaries of Part D onto the seen rows of Stage 3 (00:30Z, 42 unit files on disk, none opened; section 6.7); it ran after Part D had released the cores and was read at 02:22Z. While preparing it I split the first half by kind of real shift, saw that the pooled yield of the freeze hides a difference between plain shifts and shifts beside static structure, and fixed a tabulation of each kind on its own (00:49Z, 55 unit files on disk, none opened; section 6.6). All of this is outside the freeze and weaker than it, and none of it decides anything in this note.
- **What I did after everything had been read.** The regression check failed its three yield expectations. With that in view I wrote two more scripts: a comparison of the two cell 9 slots whose observations differ from the stage (02:23Z; section 6.7) and the follow-up of section 6.8 (02:36Z), which splits the guard into its two conditions by cell and tries a rule with two ways through. Both read rows that were already on disk, and neither builds a world. They are post hoc in full, and section 6.8 is the weakest evidence of this note. I then changed the arithmetic of the Part H proposal to fit (02:49Z).
- **The audit's second re-run.** Its expectations had waited since 21:46Z on 25 December. The run started at 02:33Z on 26 December, after Part D and the regression check had been read; the follow-up of section 6.8 and the arithmetic of the proposal were written while it ran, and neither reads a file of it. It ended and was read at 04:08Z (section 4.7). Two of its six expectations failed. With that in view I wrote one more tabulation of rows on disk (04:19Z), which is post hoc in full. Sections 5 and 6 and the sizes and costs of section 7 take nothing from the run or from that tabulation; section 7.5 cites the run.
- **What I learned last.** I ran the sync gate at 18:15Z and did not look at `origin/main` again until 04:34Z on 26 December, when sections 1 to 11, the results file and a first manifest were finished. By then it held four more commits, dated 18:24Z and 19:03Z on 25 December and 02:53Z and 02:54Z on 26 December; Note 018 is in the third. I fetched them, read what section 12 names, and changed nothing in my checkout. Then I wrote section 12 and the sentences that point to it. Nothing else in this note has seen them.
- **Run form.** Every process ran as `python -B -W error::RuntimeWarning` with one BLAS thread and one Rayon thread, through resumable unit-by-unit drivers. Each of the audit's two re-runs needed one invocation on 6 workers, Part D 1 on 7, and the regression check of section 6.7 one on six. The audit's re-runs replace one function of `round10_9_registration` inside the audit's own process and nowhere else. No file under `src/`, `tests/`, `scripts/` or `crates/` was added or changed, and no cache directory was left in them.
- **Entropy.** Item 2 drew nothing: it replays seen worlds of `1069700|10697005`. Item 3 drew `1069600|10696123` after its freeze, 8,256 and 8,256 distinct volumes in its two halves. The self-test, the previews and the rehearsal before the freeze rebuilt seen slots of `1069700|10697005` and the one world of your unit test of the helper (`1069600|10696199`). The regression check of section 6.7 rebuilt 2,242 seen slots of `1069700|10697005`, each checked against the stage's digests, and drew nothing. `1069600|10696124` and `1069700|10697006` are not drawn. `1070000` and `1080000` were never instantiated.
- **What else of mine ran.** The preview of Part D ran as one process beside the six workers of the audit. Beside the seven workers of Part D I ran short single-process jobs: the seen-row tabulations, dry runs of the reading code on rehearsal rows, dry tests of the addendum on rows of the first half, and test renders of this note. In those minutes eight processes of mine were busy, one more than my own limit of seven. It bears on the seconds of the units that were running then and on no result. Beside the six workers of the regression check I ran one single process at a time: the gathering of the second half of Part D and its readings. Beside the six workers of the audit's second re-run likewise: the follow-up of section 6.8, the arithmetic of the proposal, test renders of this note and a rehearsal of the manifest writer.
- **Environment.** Nothing was installed. The environment holds the same clean wheel as before, and the binary the child processes load has the digest you name.

## 3. Item 1: sync and digest gate

`n17_sync_gate.py` ran first and wrote `n17_sync_gate.json` at `2026-12-25T18:15:10Z`. All 8 of its claims hold.

| Claim of the sync and digest gate | Holds |
|---|---|
| the head is the commit Note 016 names, one commit on top of the commit of Note 015; it changed six files: Note 016, the index, the gate report, the gate script, the Schedule-B builder and one test file | yes |
| that commit changed no file of my review folders and not Note 015, and the working tree holds no uncommitted change under src/, tests/, scripts/ or crates/ | yes |
| of the eight module digests pinned in the design freeze of Stage 3b, seven equal the checkout and the installed binary bit for bit (the candidate arm and the binary among them); the one that differs is the Schedule-B builder, and it has the digest Note 016 names for the patched file | yes |
| Note 016, the patched builder, the gate report and the index have the digests Weaver's message quotes; Note 015, its results file and its manifest have the digests Note 016 records; the index gained 19 lines and lost none since the commit of Note 015 | yes |
| the pinned verifier, the wheel and the eight Round 10.10 sources (round10_9_registration.py among them) have the digests on record | yes |
| Weaver's gate report names the patched builder and the unchanged arm by the digests on disk, and the two cell 9 tables it compared with are my replay tables of Notes 013 and 015, byte for byte; it records 3,072 of 3,072 observations matching them, no residual overlap, no fresh entropy, no reserved root and 0.00 CU | yes |
| the child processes load the pinned binary from the environment, the parity script exits 0 on the backend rust with every check passed and no difference in a verdict, a reason or an estimate, and the three test files of the work order pass (11 + 7 + 11 = 29) | yes |
| no cache, bytecode or build directory is left under src/, tests/, scripts/ or crates/ | yes |

Two remarks.

- **The builder is the one pinned module that changed.** Its digest is `3a1477f8dd16b420b5b4307af5786c3fcfabc6de6bb61076514ea71292ee0d79`, as Note 016 names it. The candidate arm and the accelerator binary are bit for bit what the freeze of Stage 3b pinned.
- **The rename.** `allow_reserved_validation_root` is gone, and `unlocked_validation_root` takes at most one root. One script of mine calls the old name: `n13_builder_audit.py` of Note 013, at the line where it showed that the old flag lifted both locks at once. It is a committed record and I leave it as it is; run against the patched builder it would stop at that call, which is the finding it reported, now fixed. No script of this note passes either name, and none of them unlocks anything.

## 4. Item 2: the zero-entropy audit of Decision 43

### 4.1 What I fixed before looking, and how the audit works

You asked whether the `(caa + cbb) * kern_e` product in `_joint_multistation_pair_cov` explains the swing of the Stage 6 profile gates with direction and lattice position, which Stage 6 quantity moves, and what happens to the false `SUPPORT`s on cell 14 if `Sigma_E` and `Sigma_O` are computed from the smoothed fields.

- **Expectations first.** `n17_d43_expectations.json` holds nine expectations, X1 to X9, each with what would count against it. It was written at `2026-12-25T18:32:06Z`, before I had tabulated the committed rows by lattice position and direction and before any world was replayed. Its digest is `37d57b90b03a61f4dc33f1a5f88ebb2a2f92dd2e0e32ed1cd07a20679e46e0ee`; the tables, the validation, the run and the reading all name it.
- **The sample was fixed in that file too.** The 16 parents of Stage 3a, three families, two pitches, and the six cells whose chart B is on the 1.08 times coarser grid (2, 3, 10, 14, 16, 19): 8,256 observations, 2,064 in each of the four combinations of lattice position and direction. The two regression slots of Decision 40 are replayed as well and reported apart (96 rows).
- **Seen worlds only.** Every one of the 8,352 rebuilt observations has the digest of its committed row of Notes 013 and 015; 0 differ. Nothing new was drawn.
- **Three covariances.** The audit script rebinds the function inside its own process; nothing under `src/` is touched. For every main call of the evaluator it keeps the Stage 6 inputs and computes the two profile statistics three times: with **the code's** matrices; with **the counterfactual**, which is the covariance the smoothed station fields have under the noise model the code itself assumes (white, or a separable exponential with the lengths the evaluator estimates), taken exactly through the trilinear stencils and the smoothing; and with **the law of the noise**, the same exact propagation of the law the noise was really drawn from. No evaluator has the third on real data. It is here as the yardstick.
- **The arm re-run under the counterfactual.** Every layer of the arm was then evaluated again on the sample with the counterfactual put in for every call of the function, so each verdict under it is on record. A second re-run, with the law of the noise put in, had to wait until Part D and the regression check of section 6.7 had released the cores. Its expectations were written before it, and it is in 4.7.
- **Validation before the run.** Four units with the hook installed but returning the code's own matrices: 344 rows, all equal to the committed rows in every column, and my copy of the Stage 6 arithmetic agrees with the evaluator's to four decimals in 344 of 344 calls.

|  | About | Confidence I gave | Outcome |
|---|---|---|---|
| X1 | the committed row tables (64 parents of 1069700, 10697005) | high for the counts, medium for the layer | held |
| X2 | the mechanism under white noise | medium | held |
| X3 | the lateral correlation switch | medium | held |
| X4 | what moves and what does not | medium-low: I have not measured any of this | held |
| X5 | correlated-noise worlds | low | held |
| X6 | Sigma computed from the smoothed fields (same noise model as the code: white, or the separable exponential with the estimated lengths) | (a) high, (b) medium, (c) low | **failed** |
| X7 | cell 14 under the changed Sigma, 16 parents of Stage 3a, all layers re-run | low to medium: this is the part that has to be measured | held |
| X8 | the other spb = 1.08 cells under the changed Sigma (2, 3, 10, 16, 19) | low | held |
| X9 | the committed row tables, cells at equal chart pitch (spb = 1.0) | medium | **failed** |

Seven held. Two failed: X6 in its part (a), and X9. Both are in 4.4 and 4.6.

### 4.2 Your counts reproduce

| Reference layer, 64 parents, cells with chart B on the coarser grid | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` | Equal to Note 016 |
|---|---|---|---|---|---|
| rows signed | 1,710 | 1,256 | 768 | 1,810 | yes |
| rows ending with the even-profile reason | 2,905 | 3,985 | 5,076 | 2,550 | yes |
| rows ending with the odd-profile reason | 424 | 774 | 905 | 423 | yes |
| cell 14, rows signed | 253 | 139 | 79 | 283 | yes |
| cell 14, false `SUPPORT`s among them | 253 | 139 | 79 | 280 | not given there |

This is the reference layer on the 33,024 positive-family rows at the unequal chart pitch, read from my committed tables (62,720 rows). Every count equals section 1.5 of Note 016. The columns you found flat are flat:

| Cell 14, 64 parents, mean of a row column | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` |
|---|---|---|---|---|
| `rho_hat` | 0.2235 | 0.2238 | 0.2276 | 0.2261 |
| `p_out_op_null` | 0.1318 | 0.1279 | 0.1535 | 0.1455 |
| `corr_peak` | 0.6848 | 0.6958 | 0.6897 | 0.6946 |
| noise variance as committed over the calibrated one | 1.8386 | 1.8312 | 2.9789 | 2.9958 |

The last line differs by lattice position and not by direction, so it is not the source of an interaction of the two.

### 4.3 Which quantity moves: the covariance, not the residuals

| Cells 2, 3 and 10, stations weighted equally, median | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` | Largest over smallest |
|---|---|---|---|---|---|
| mean square of the even residual | 0.00546 | 0.00465 | 0.00557 | 0.00502 | 1.199 |
| mean square of the odd residual | 0.00435 | 0.00379 | 0.00407 | 0.00374 | 1.164 |

In cells 2, 3 and 10, whose textures do not change with depth, the mean squares of the even and of the odd residual, with the stations weighted equally so that no covariance enters, differ between the four combinations by a factor of at most 1.199 and 1.164. The numerators of `gof_even_joint` and `gof_odd_joint` do not carry the swing. The denominators do:

| Main calls of the 16 parents | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` |
|---|---|---|---|---|
| white noise: variance the smoothed even field has, over the code's diagonal (exact, median over both pitches) | 1.43 | 1.73 | 2.00 | 1.45 |
| correlated noise: the same | 3.07 | 3.48 | 3.77 | 2.93 |
| white noise: lateral correlation length the evaluator estimates, voxels (median) | 0.00 | 0.00 | 0.49 | 0.49 |
| white noise: factor that length puts on the code's own covariance (median) | 1.00 | 1.00 | 1.72 | 1.60 |
| correlated noise: lateral correlation length the evaluator estimates, voxels (median) | 0.59 | 0.59 | 0.70 | 0.71 |
| correlated noise: factor that length puts on the code's own covariance (median) | 1.98 | 2.19 | 4.00 | 3.50 |
| white noise, 8.640 µm: the counterfactual covariance over the exact one (median) | 1.01 | 1.01 | 1.71 | 1.76 |
| white noise, 9.362 µm: the counterfactual covariance over the exact one (median) | 1.01 | 1.01 | 1.72 | 1.72 |
| correlated noise, 8.640 µm: the counterfactual covariance over the exact one (median) | 0.49 | 0.49 | 0.61 | 0.61 |
| correlated noise, 9.362 µm: the counterfactual covariance over the exact one (median) | 0.48 | 0.48 | 0.62 | 0.61 |

- **Your suspect is confirmed, and it is wider than the swing shows.** The code's diagonal is below the variance the smoothed even field really has in all four combinations, not only in the two that sign less: by 1.43 to 2.00 under white noise. An interpolated chart carries noise that the interpolation has already smoothed, and the smoothing that follows removes less of it than `kern_e` assumes: the product treats two attenuations of the same high frequencies as if they were independent. The two combinations with the larger deficit, on centres `B_to_A` and half way `A_to_B`, are the two that reject more profiles and sign less. Measured on the realised noise of the seen worlds, the ratio is within 20 % of the model I had written down beforehand in every combination and at both pitches (X2; table `d43_variance` of the results file).
- **A second mechanism decides which two.** In white-noise worlds the evaluator's lateral correlation length is zero at the lattice on voxel centres and about half a voxel at the lattice half way: there the chart's own interpolation looks like laterally correlated noise to the estimator. That switches on the code's correlation multiplier and raises its own covariance by 1.72 and 1.60 at half way. Without the switch the deficit at half way would be larger than in either combination on centres: 3.45 and 2.42 at 8.640 µm in the model I wrote down beforehand. The four-way pattern is the product of the missing interpolation term and this switch (X3).
- **Under correlated noise the deficit is about threefold in every combination** (2.93 to 3.77; X5). It has the same sign everywhere, so it does not show as a swing, and it is the larger effect: in correlated-noise worlds the profile gates are far too strict in all four combinations.

### 4.4 The profile gates under three covariances

| Quantity | Covariance | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` |
|---|---|---|---|---|---|
| all worlds: share of main calls with `gof_even_joint` above 2.5 | the code's | 0.394 | 0.517 | 0.589 | 0.318 |
| all worlds: share of main calls with `gof_even_joint` above 2.5 | the counterfactual | 0.083 | 0.072 | 0.024 | 0.021 |
| all worlds: share of main calls with `gof_even_joint` above 2.5 | the law of the noise | 0.049 | 0.041 | 0.054 | 0.041 |
| all worlds: share with `gof_odd_joint` above 2.5 | the code's | 0.153 | 0.303 | 0.499 | 0.175 |
| all worlds: share with `gof_odd_joint` above 2.5 | the counterfactual | 0.015 | 0.016 | 0.000 | 0.000 |
| all worlds: share with `gof_odd_joint` above 2.5 | the law of the noise | 0.014 | 0.012 | 0.013 | 0.014 |
| white noise: the even statistic on the realised noise alone, median (1 when calibrated) | the code's | 1.36 | 1.61 | 1.95 | 1.43 |
| white noise: the even statistic on the realised noise alone, median (1 when calibrated) | the counterfactual | 0.95 | 0.95 | 0.57 | 0.57 |
| white noise: the even statistic on the realised noise alone, median (1 when calibrated) | the law of the noise | 0.97 | 0.97 | 0.99 | 1.02 |
| correlated noise: the even statistic on the realised noise alone, median (1 when calibrated) | the code's | 2.29 | 2.63 | 2.71 | 2.08 |
| correlated noise: the even statistic on the realised noise alone, median (1 when calibrated) | the counterfactual | 1.55 | 1.58 | 1.19 | 1.16 |
| correlated noise: the even statistic on the realised noise alone, median (1 when calibrated) | the law of the noise | 1.03 | 1.05 | 1.01 | 1.02 |
| correlated noise: share of main calls with `gof_even_joint` above 2.5 | the code's | 0.571 | 0.753 | 0.764 | 0.422 |
| correlated noise: share of main calls with `gof_even_joint` above 2.5 | the counterfactual | 0.092 | 0.084 | 0.036 | 0.031 |
| correlated noise: share of main calls with `gof_even_joint` above 2.5 | the law of the noise | 0.000 | 0.000 | 0.002 | 0.002 |

- **With the code's covariance** `gof_even_joint` exceeds 2.5 in 0.318 to 0.589 of the main calls, by combination. The same statistic on the realised noise alone, which is 1 when the covariance is right, has a median of 1.36 to 1.95 under white noise and 2.08 to 2.71 under correlated noise.
- **With the law of the noise** the statistic is calibrated in every combination and under both noise models (medians 0.97 to 1.05), and the swing is gone: 0.041 to 0.054 of the main calls exceed 2.5. So the whole swing with direction and lattice position is an artefact of the covariance. Nothing in the worlds asks for it. What is left under the true covariance is misfit of the profile model, and it shows where the noise is small: under white noise, hardly at all under correlated noise.
- **The counterfactual removes the dependence on direction but not on the lattice.** At the lattice half way it over-covers white noise (median 0.57): the estimated lateral length has already counted the interpolation once, and the exact propagation counts it a second time. Under correlated noise it under-covers everywhere (1.16 to 1.58), because a separable exponential is not the law of this noise. That is why X6 failed in part (a): I expected 0.85 to 1.15 in every white-noise combination.

So replacing the product by an exact propagation, and nothing else, gives an evaluator that is still miscalibrated by lattice position and by noise model, in another pattern than today's. A repair needs a noise model that is right on an interpolated chart and under correlated noise as well. The plainest candidate I can see is to measure the covariance of the smoothed fields on the outward slab directly, through the same stencils and the same smoothing, and not to model it. I have not tested that.

### 4.5 What the counterfactual does to the decisions

| All 8,256 rows of the sample | Count | Covariance | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` | All |
|---|---|---|---|---|---|---|---|
| reference (`exp1010` with the routing) | rows signed | as committed | 427 | 315 | 200 | 440 | 1,382 |
| reference (`exp1010` with the routing) | rows signed | changed | 596 | 586 | 569 | 573 | 2,324 |
| reference (`exp1010` with the routing) | even-profile reason | as committed | 813 | 1,068 | 1,215 | 657 | 3,753 |
| reference (`exp1010` with the routing) | even-profile reason | changed | 171 | 149 | 49 | 44 | 413 |
| reference (`exp1010` with the routing) | odd-profile reason | as committed | 86 | 186 | 243 | 129 | 644 |
| reference (`exp1010` with the routing) | odd-profile reason | changed | 16 | 22 | 0 | 0 | 38 |
| `x13c` | rows signed | as committed | 243 | 184 | 118 | 244 | 789 |
| `x13c` | rows signed | changed | 289 | 275 | 262 | 262 | 1,088 |
| `x13c` | even-profile reason | as committed | 813 | 1,068 | 1,215 | 657 | 3,753 |
| `x13c` | even-profile reason | changed | 171 | 149 | 49 | 44 | 413 |
| `x13c` | odd-profile reason | as committed | 86 | 186 | 243 | 129 | 644 |
| `x13c` | odd-profile reason | changed | 16 | 22 | 0 | 0 | 38 |

With the counterfactual the reference signs 596, 586, 569 and 573 rows in the four combinations where it signed 427, 315, 200 and 440: the largest over the smallest falls from 2.200 to 1.047. The rows ending with the even-profile reason fall from 3,753 to 413, and what is left is unequal by lattice, as 4.4 says it must be.

Cell 14, the part you asked me to watch:

| False `SUPPORT`s on cell 14, 16 parents, 4,608 rows | Covariance | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` | All |
|---|---|---|---|---|---|---|
| reference (`exp1010` with the routing) | as committed | 55 | 25 | 26 | 59 | 165 |
| reference (`exp1010` with the routing) | with the covariance of the smoothed fields | 87 | 81 | 55 | 73 | 296 |
| `x11g` | as committed | 16 | 8 | 5 | 12 | 41 |
| `x11g` | with the covariance of the smoothed fields | 36 | 25 | 11 | 19 | 91 |
| `x13c` | as committed | 0 | 0 | 0 | 0 | 0 |
| `x13c` | with the covariance of the smoothed fields | 0 | 0 | 0 | 0 | 0 |
| one-ratio shadow | as committed | 0 | 0 | 0 | 0 | 0 |
| one-ratio shadow | with the covariance of the smoothed fields | 0 | 0 | 0 | 0 | 0 |
| reference, white-noise worlds | as committed | 43 | 19 | 24 | 55 | 141 |
| reference, white-noise worlds | with the covariance of the smoothed fields | 54 | 54 | 47 | 56 | 211 |
| reference, correlated-noise worlds | as committed | 12 | 6 | 2 | 4 | 24 |
| reference, correlated-noise worlds | with the covariance of the smoothed fields | 33 | 27 | 8 | 17 | 85 |

| Scene of cell 14 | Rows | Reference, as committed | Reference, changed | `x13c`, as committed | `x13c`, changed |
|---|---|---|---|---|---|
| share 0.5 slope 0.5 | 576 | 4 | 3 | 0 | 0 |
| share 0.5 slope 1.0 | 576 | 4 | 6 | 0 | 0 |
| share 0.5 slope 2.0 | 576 | 8 | 22 | 0 | 0 |
| share 0.5 slope 3.0 | 576 | 3 | 11 | 0 | 0 |
| share 0.8 slope 0.5 | 576 | 17 | 17 | 0 | 0 |
| share 0.8 slope 1.0 | 576 | 73 | 88 | 0 | 0 |
| share 0.8 slope 2.0 | 576 | 50 | 102 | 0 | 0 |
| share 0.8 slope 3.0 | 576 | 6 | 47 | 0 | 0 |

- **Your caution is right.** The reference's false `SUPPORT`s on cell 14 rise from 165 to 296, by 79.4 %, and the two suppressed combinations rise most (25 to 81 and 26 to 55). The miscalibrated gates have been refusing oblique shared structure by accident, and taking the miscalibration away hands that load to the guards.
- **The rise is largest where Stage 3b failed.** At a share of 0.50 and slopes of 2 and 3 µm per voxel the reference's false `SUPPORT`s go from 8 and 3 to 22 and 11.
- **`x13c` signs no false `SUPPORT` on cell 14 in these 16 parents, before or after** (0 and 0), and neither does the one-ratio shadow. `x11g` alone goes from 41 to 91. The 16 parents are those of Stage 3a, where `x13c` was clean as committed too; this is no evidence that the guard holds under the heavier load.

The other five cells:

| `SUPPORT` of a `CORRECT` proposal, cells 2, 3, 10, 16, 19 (1,727 such rows of 3,648) | Covariance | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` | All | False decisions |
|---|---|---|---|---|---|---|---|
| reference (`exp1010` with the routing) | as committed | 179 | 138 | 89 | 178 | 584 | 0 |
| reference (`exp1010` with the routing) | with the covariance of the smoothed fields | 222 | 212 | 201 | 194 | 829 | 0 |
| `x11g` | as committed | 179 | 138 | 89 | 171 | 577 | 0 |
| `x11g` | with the covariance of the smoothed fields | 222 | 212 | 200 | 191 | 825 | 0 |
| `x13c` | as committed | 127 | 90 | 63 | 122 | 402 | 0 |
| `x13c` | with the covariance of the smoothed fields | 152 | 137 | 137 | 129 | 555 | 0 |
| one-ratio shadow | as committed | 136 | 100 | 71 | 125 | 432 | 0 |
| one-ratio shadow | with the covariance of the smoothed fields | 152 | 137 | 137 | 129 | 555 | 0 |

`x13c` signs 555 `CORRECT` proposals where it signed 402, a rise of 38.1 %, and no layer makes a false decision in these cells before or after. The gain is in cell 2 (56 to 72 of 191) and in cell 19 (346 to 483 of 768); cell 16 stays at none.

The two regression slots of Decision 40:

| False `SUPPORT`s in the two regression slots of Decision 40 (96 rows) | As committed | With the covariance of the smoothed fields |
|---|---|---|
| reference (`exp1010` with the routing) | 42 | 45 |
| `x11g` | 24 | 28 |
| `x13c` | 3 | 3 |
| one-ratio shadow | 3 | 3 |

| Parent | Observation | Direction | Share | Slope | Proposal | `x13c`, as committed | `x13c`, changed |
|---|---|---|---|---|---|---|---|
| 43 | 29 | `B_to_A` | 0.50 | 0.5 | `s0.5_sh50_off_18` | `SUPPORT` | `SUPPORT` |
| 43 | 40 | `B_to_A` | 0.50 | 2.0 | `s2_sh50_off_extrap` | `SUPPORT` | `SUPPORT` |
| 43 | 41 | `B_to_A` | 0.50 | 2.0 | `s2_sh50_off_18` | `SUPPORT` | `SUPPORT` |

The three false `SUPPORT`s of parent 43 are the same three rows before and after, and the rows of parent 4 stay refused. On these slots the change of covariance neither cures the failure of the guard nor adds to it.

### 4.6 Equal chart pitch: expectation X9 failed

| Reference layer, 64 parents, cells at equal chart pitch | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` |
|---|---|---|---|---|
| rows | 3,264 | 3,264 | 3,264 | 3,264 |
| rows signed | 480 | 477 | 465 | 474 |
| rows ending with the even-profile reason | 168 | 194 | 146 | 139 |
| of these, in white-noise worlds | 1 | 0 | 0 | 0 |
| share with the even-profile reason | 0.0515 | 0.0594 | 0.0447 | 0.0426 |

I expected more profile rejections at the lattice half way than on centres at equal pitch. There are fewer (0.0447 and 0.0426 against 0.0515 and 0.0594). In white-noise worlds at equal pitch the even-profile reason ends 1 of 6,528 rows: what rejections there are at equal pitch are under correlated noise, which agrees with the threefold deficit of 4.3. My reading afterwards is that at equal pitch and half way the switch of 4.3 makes up for the missing term, or more. The audit does not measure that: its sample is the six cells at unequal pitch.

### 4.7 A second re-run: every layer under the law of the noise

The counterfactual of 4.5 is itself miscalibrated (4.4), so its counts say what one wrong covariance does in place of another. The worlds are synthetic, and the law the noise was drawn from is known. I therefore ran every layer of the arm on the same sample once more, with that covariance put in for every call of the function. No evaluator has it on real data. It is here as a yardstick for what a calibrated profile gate hands to the guards.

- **Expectations first.** `n17_d43_oracle_expectations.json` holds six, Y1 to Y6, each with what would count against it. It was written at `2026-12-25T21:46:37Z`: after the reading of 4.2 to 4.6, while Part D was running, and before any table of Part D was gathered. They are not blind. I had the Stage 6 statistics of every main call under all three covariances, so Y6 only checks my copy of that arithmetic. The other five rest on an assumption the file states: that the covariance enters the reference at Stage 6 and nowhere else, so that a call which passes Stage 6 under two covariances ends the same way under both.
- **The run.** 98 units and 8,352 observations on 6 workers in one invocation, on the backend `rust`; every observation has the digest of its committed row, and no evaluation raised. It took 9.34 core-hours. It ran on 26 December, after Part D and the regression check had been read, and was read at 04:08Z. Sections 5 and 6 and the sizes and costs of section 7 take nothing from it.
- **What I wrote it for, and what it is now.** The expectations file names a second purpose: a stress arm for Part H under this covariance. I no longer propose that arm. Since the regression check the open question is the yield of the guard on tilted sheets and folds, and Part H as proposed runs on the covariance as committed (7.5). The run stands as a measurement of the load, and item 51 of section 10 rests on it.

|  | About | Confidence I gave | Outcome |
|---|---|---|---|
| Y1 | the reference by combination | medium | held |
| Y2 | cell 14, the reference | medium | **failed** |
| Y3 | cell 14, the guarded layers | medium | held |
| Y4 | the other cells (2, 3, 10, 16, 19) | medium | **failed** |
| Y5 | the two regression slots of Decision 40 | medium to high | held |
| Y6 | my copy of the Stage 6 arithmetic under another covariance | high | held |

Four held. Y2 failed in its split by noise model, and Y4 failed. Both failures have one cause, which I found afterwards; it is at the end of this section and it is post hoc.

| Reference layer, rows signed: largest over smallest of the four combinations | as committed (the code's) | the counterfactual | the law of the noise (no evaluator has it) |
|---|---|---|---|
| all rows of the sample | 2.200 | 1.047 | 1.067 |

**The swing is gone under a covariance that is right.** The reference signs 572, 551, 536 and 551 rows in the four combinations (Y1 held). That is 2,210 rows where it signs 1,382 as committed and 2,324 under the counterfactual. Table `d43o_all_rows` of the results file has every count by layer.

| False `SUPPORT`s on cell 14, 16 parents, 4,608 rows | Covariance | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` | All |
|---|---|---|---|---|---|---|
| reference (`exp1010` with the routing) | as committed (the code's) | 55 | 25 | 26 | 59 | 165 |
| reference (`exp1010` with the routing) | the counterfactual | 87 | 81 | 55 | 73 | 296 |
| reference (`exp1010` with the routing) | the law of the noise (no evaluator has it) | 73 | 62 | 73 | 91 | 299 |
| `x11g` | as committed (the code's) | 16 | 8 | 5 | 12 | 41 |
| `x11g` | the counterfactual | 36 | 25 | 11 | 19 | 91 |
| `x11g` | the law of the noise (no evaluator has it) | 26 | 18 | 23 | 27 | 94 |
| `x13c` | as committed (the code's) | 0 | 0 | 0 | 0 | 0 |
| `x13c` | the counterfactual | 0 | 0 | 0 | 0 | 0 |
| `x13c` | the law of the noise (no evaluator has it) | 0 | 0 | 0 | 0 | 0 |
| one-ratio shadow | as committed (the code's) | 0 | 0 | 0 | 0 | 0 |
| one-ratio shadow | the counterfactual | 0 | 0 | 0 | 0 | 0 |
| one-ratio shadow | the law of the noise (no evaluator has it) | 0 | 0 | 0 | 0 | 0 |
| reference, white-noise worlds | as committed (the code's) | 43 | 19 | 24 | 55 | 141 |
| reference, white-noise worlds | the counterfactual | 54 | 54 | 47 | 56 | 211 |
| reference, white-noise worlds | the law of the noise (no evaluator has it) | 53 | 53 | 68 | 85 | 259 |
| reference, correlated-noise worlds | as committed (the code's) | 12 | 6 | 2 | 4 | 24 |
| reference, correlated-noise worlds | the counterfactual | 33 | 27 | 8 | 17 | 85 |
| reference, correlated-noise worlds | the law of the noise (no evaluator has it) | 20 | 9 | 5 | 6 | 40 |

- **The load on the guards is about 1.8 times today's, as the counterfactual said.** The reference signs 299 false `SUPPORT`s on cell 14 of the sample, against 165 as committed and 296 under the counterfactual.
- **The two totals agree by accident.** Under white noise the law of the noise gives 259 where the counterfactual gave 211, and under correlated noise 40 where it gave 85. I had expected 195 to 215 and 80 to 98, so Y2 failed on both counts.
- **`x13c` signs no false `SUPPORT` on cell 14 of the sample under any of the three**, and neither does the one-ratio shadow. `x11g` signs 41, 91 and 94 (Y3 held). As in 4.5 this is no evidence that the lag test holds under the heavier load: these are the 16 parents of Stage 3a, where it was clean as committed. Table `d43o_cell14_scenes` has the counts by share and slope.

| `SUPPORT` of a `CORRECT` proposal, cells 2, 3, 10, 16, 19 (1,727 such rows of 3,648) | Covariance | on centres, `A_to_B` | on centres, `B_to_A` | half way, `A_to_B` | half way, `B_to_A` | All | False decisions |
|---|---|---|---|---|---|---|---|
| reference (`exp1010` with the routing) | as committed (the code's) | 179 | 138 | 89 | 178 | 584 | 0 |
| reference (`exp1010` with the routing) | the counterfactual | 222 | 212 | 201 | 194 | 829 | 0 |
| reference (`exp1010` with the routing) | the law of the noise (no evaluator has it) | 212 | 199 | 192 | 189 | 792 | 0 |
| `x11g` | as committed (the code's) | 179 | 138 | 89 | 171 | 577 | 0 |
| `x11g` | the counterfactual | 222 | 212 | 200 | 191 | 825 | 0 |
| `x11g` | the law of the noise (no evaluator has it) | 212 | 199 | 191 | 187 | 789 | 0 |
| `x13c` | as committed (the code's) | 127 | 90 | 63 | 122 | 402 | 0 |
| `x13c` | the counterfactual | 152 | 137 | 137 | 129 | 555 | 0 |
| `x13c` | the law of the noise (no evaluator has it) | 143 | 125 | 128 | 121 | 517 | 0 |
| one-ratio shadow | as committed (the code's) | 136 | 100 | 71 | 125 | 432 | 0 |
| one-ratio shadow | the counterfactual | 152 | 137 | 137 | 129 | 555 | 0 |
| one-ratio shadow | the law of the noise (no evaluator has it) | 143 | 125 | 128 | 121 | 517 | 0 |

`x13c` signs 517 `CORRECT` proposals, against 402 as committed and 555 under the counterfactual. I had expected 540 to 585, so Y4 failed. No layer makes a false decision in these cells under any of the three. A covariance that is right would give the committed candidate about 1.29 times its present yield on these cells, where the counterfactual promised 1.38 times.

| False `SUPPORT`s in the two regression slots of Decision 40 (96 rows) | as committed (the code's) | the counterfactual | the law of the noise (no evaluator has it) |
|---|---|---|---|
| reference (`exp1010` with the routing) | 42 | 45 | 33 |
| `x11g` | 24 | 28 | 21 |
| `x13c` | 3 | 3 | 3 |
| one-ratio shadow | 3 | 3 | 3 |

`x13c` signs the same three false `SUPPORT`s of parent 43 under all three covariances, and the rows of parent 4 stay refused (Y5 held; table `d43o_regression_rows`). The failure of Stage 3b does not come from the covariance, and a covariance that is right does not cure it.

**Why Y2 and Y4 failed: the covariance acts a second time (post hoc).** Y6 held to the row, so my copy of Stage 6 says rightly how a call ends at the profile statistics under another covariance. What failed is the assumption that nothing else changes, and the code shows why. For every width of its profile grid the evaluator forms a chi-square of the odd residual with the inverse of `Sigma_O`, and keeps as admissible every width within a tolerance of the best one. The tolerance is a multiple of the spread that a calibrated chi-square has, and it does not move with the covariance (`round10_10_registration.py`, lines 768 to 790). Every admissible width then gets a fit of its own: one that cannot be excluded withholds the decision, and the bounds are the envelope over all of them (lines 909 to 1018). A covariance that is too small makes every chi-square too large, so too few widths count as admissible, and the evaluator signs where a calibrated one would withhold.

My row tables record the two ends of the admissible widths of every observation. After the reading I tabulated their span under the three covariances, and split the change of three counts into the part through the profile statistics and the part among rows that pass them under both (`n17_d43_oracle_width.py`). Nothing was written down before it, and it builds no world.

| Span of the admissible widths of the profile, voxels (POST HOC) | Rows | Mean, as committed | Mean, the counterfactual | Mean, the law of the noise | Rows whose span under the law of the noise is wider than as committed | narrower than under the counterfactual | wider than under the counterfactual |
|---|---|---|---|---|---|---|---|
| white noise, on centres | 2,064 | 0.71 | 1.01 | 0.99 | 1,398 | 119 | 16 |
| white noise, half way | 2,064 | 0.58 | 1.47 | 0.91 | 1,522 | 1,768 | 0 |
| correlated noise, on centres | 2,064 | 1.30 | 1.79 | 2.64 | 1,535 | 215 | 1,017 |
| correlated noise, half way | 2,064 | 1.32 | 2.23 | 2.79 | 1,617 | 382 | 785 |

| Count on the sample, from the counterfactual to the law of the noise (POST HOC) | Under the counterfactual | Under the law of the noise | Through the profile statistics: gained | lost | Past them under both: gained | their span (narrower, equal, wider) | Past them under both: lost | their span (narrower, equal, wider) |
|---|---|---|---|---|---|---|---|---|
| false `SUPPORT`s of the reference on cell 14 | 296 | 299 | 5 | 9 | 55 | 54, 1, 0 | 48 | 0, 0, 48 |
| `SUPPORT` of a `CORRECT` proposal by `x13c`, cells 2, 3, 10, 16, 19 | 555 | 517 | 0 | 6 | 10 | 10, 0, 0 | 42 | 0, 0, 42 |
| rows signed by the reference | 2,324 | 2,210 | 79 | 112 | 118 | 117, 1, 0 | 199 | 0, 0, 199 |

- **Between the counterfactual and the law of the noise** 7,364 of the 8,256 rows pass the profile statistics under both. Among them the reference signs 118 rows under the law of the noise only, and in 117 of them the span is narrower there. It signs 199 under the counterfactual only, in all of them the span is wider under the law of the noise, and all are refused with one of the two reasons that the admissible widths give. Of the 3,554 rows whose span is equal, one changes.
- **That accounts for both failures.** Under white noise the counterfactual is too wide at the lattice half way: the span is narrower under the law of the noise in 1,768 of the 2,064 rows there. So under white noise 54 more false `SUPPORT`s on cell 14 come through, each with a narrower span; the table of cell 14 above has the rise at the lattice half way and none on centres. Under correlated noise the counterfactual is too narrow on average: the mean span is 2.64 voxels against 1.79 on centres, and 2.79 against 2.23 half way. Under correlated noise 48 false `SUPPORT`s on cell 14 and 42 right decisions of `x13c` are withheld, each with a wider span.

| Count on the sample, from as committed to the law of the noise (POST HOC) | As committed | Under the law of the noise | Through the profile statistics: gained | lost | Past them under both: gained | their span (narrower, equal, wider) | Past them under both: lost | their span (narrower, equal, wider) |
|---|---|---|---|---|---|---|---|---|
| false `SUPPORT`s of the reference on cell 14 | 165 | 299 | 160 | 0 | 0 | 0, 0, 0 | 26 | 0, 0, 26 |
| `SUPPORT` of a `CORRECT` proposal by `x13c`, cells 2, 3, 10, 16, 19 | 402 | 517 | 130 | 5 | 28 | 0, 6, 22 | 38 | 0, 0, 38 |
| rows signed by the reference | 1,382 | 2,210 | 1,002 | 11 | 0 | 0, 0, 0 | 163 | 0, 0, 163 |

- **The covariance as committed errs in two directions at once.** Its spans are the narrowest of the three: under the law of the noise the span is wider in 6,072 of the 8,256 rows and narrower in 115. At the profile statistics the committed covariance refuses too much: 1,002 rows of the sample are stopped there as committed and signed under the law of the noise. Past them it excludes widths it has no ground to exclude: of the 1,382 rows the committed reference signs, 163 pass the profile statistics under both and are not signed under the law of the noise, every one with a wider span there. Among them are 26 of its 165 false `SUPPORT`s on cell 14.
- **For `x13c` a third route shows.** The lag test needs two further runs of the evaluator with fewer stations. In 28 right decisions that the reference signed as committed, one or both of those runs gave no ratio and `x13c` refused; under the law of the noise the ratios form and it signs (table `d43o_width_reasons_old`).

This is a tabulation of rows on disk. It shows that among the rows that pass the profile statistics the reference's changes of verdict go with the span, in every row but one. It is not a measurement of what a corrected evaluator would do, because a correction would also have to say what the tolerance should be.

### 4.8 What I conclude, and what I recommend

1. **Confirmed.** The swing of the profile gates with direction and lattice position is produced by `Sigma_E` and `Sigma_O` as `_joint_multistation_pair_cov` computes them. The residuals do not move, and under the true covariance there is no swing: the largest over the smallest of the four signed counts is 2.200 as committed, 1.047 under the counterfactual and 1.067 under the law of the noise.
2. **It has three parts, not one.** The product of the per-pixel factor and `kern_e`, which you named; the lateral-length multiplier, which reads interpolation as correlated noise; and, larger than both and blind to direction, a covariance about three times too small under correlated noise.
3. **Exact propagation alone is not a calibration** (4.4). On cell 14 it gives the right total of false `SUPPORT`s for the wrong reasons: too few under white noise and about twice too many under correlated noise (4.7).
4. **The interaction with the guards is real and I have put a number on it** for seen worlds: on cell 14 the reference signs about 1.8 times as many false `SUPPORT`s under either of the two other covariances (165, 296 and 299), and about three times as many at a share of 0.50 and slopes of 2 and 3. `x13c` signs 402, 555 and 517 right decisions in the other cells, and nothing false that it did not sign before.
5. **The covariance reaches past the profile gates** (4.7, post hoc). It also sets which widths of the profile count as admissible, and as committed that set is too narrow: of the 1,382 rows the committed reference signs on the sample, 163 are not signed under the law of the noise though they pass its profile statistics, each with a wider set of admissible widths there. A corrected covariance therefore changes two things with opposite signs, and the tolerance of the admissible widths has to be looked at in the same change.
6. **My recommendation** is in section 10: keep the covariance as committed while the guard is repaired, and treat the covariance as a change of its own with its own freeze. The same product stands in four sibling places that neither re-run touched (`round10_10_registration.py` lines 389 to 394, `round10_11_candidate_arm.py` lines 312 to 316, `round10_9_registration.py` lines 1072 and 1073, `round10_8_registration.py` lines 1734 to 1740); a repair has to look at all of them.

What the audit cannot show: these are 16 seen parents and two re-runs. The counts under the two other covariances say what each would have done on worlds already seen. They are not a safety result for any evaluator.

## 5. Item 3: Round 10.12 Part D

### 5.1 The freeze, and what came before it

`n17_partd_freeze.json` was written at `2026-12-25T21:01:55Z` (SHA-256 `93c8590aec20cd39d6ecb5a7718b7418aa3899ab8fe166913f44b720ec35f315`). The first line of the run's own log is later and counts no unit done; `n17_partd.py freeze` refuses to write when a unit file exists. Three things came before it, all on seen worlds:

- **A self-test of the driver**, 14 claims, all holding. The ones that matter most: my composition of a scene gives the builder's own volume, digest for digest, wherever the builder has the scene; my copy of the arm's peak finder returns the arm's lag, correlation and edge flag exactly; on planted scenes without noise the statistics return what was planted (oblique structure by itself: the built slope within 5 % and under 0.1 voxel at zero separation; a planted shift: every lag within 1 µm).
- **A preview** of the statistics on eight seen slots of `1069700|10697005`, the slot of the Stage 3b failure among them, and **a rehearsal** of all 86 scenes through both tiers on two seen worlds (172 scene-directions; one of the two is the world of your unit test of the helper, `1069600|10696199`).
- **A dry run of the selection and reading code** on the rehearsal rows, as a test of the code. I saw the cut-points it gave. None of them is used anywhere.

The freeze says what I changed after looking at seen worlds, and I repeat it here because it bears on how much the predictions are worth: the candidates C11 to C14, the statistic `drift_excess_um_per_vx`, the second family of cuts and prediction P16 were added after the previews and the rehearsal, and the intervals of the predictions were set with the seen numbers in view. No cut-point comes from a seen world.

### 5.2 The design

**Worlds.** `1069600|10696123`, drawn here for the first time and spent with this note. The 32 parents of Schedule B with sign product +1, which hold every combination of lattice position, noise model and faint corner four times; three families (`F3`, `F4`, `F6`); two pitches; 86 scenes: 192 units, 16,512 volumes, each on a stream of its own, and 33,024 scene-directions. The geometry is `separated_dz2p50` with chart B on the 1.08 times coarser grid, as in the cells where Stage 3b failed. The two surfaces are 2.5 voxels apart.

| Kind | Scenes in a unit | What it is | A correspondence exists |
|---|---|---|---|
| K0 | 1 | two unrelated sheet textures | no |
| K6 | 2 | unrelated sheets with a shared texture that does not move with depth, shares 0.35 and 0.80 | no |
| K1 | 32 | unrelated sheets with a shared texture that moves with depth: shares 0.35, 0.50, 0.65, 0.80; slopes 0.5, 1, 2, 3 µm per voxel; along and across the jump direction (the scene of cell 14) | no |
| K2 | 2 | a real shift alone, 15 and 18 µm | yes |
| K3 | 1 | an 18 µm shift beside static shared texture at a share of 0.35 (the scene of cell 15) | yes |
| K4 | 36 | an 18 µm shift on top of each of the 32 scenes of K1, built by `materialize_shift_on_oblique_observations`; and four at a share of 0.50 whose drift runs against the shift | yes |
| K5 | 12 | an 18 µm shift whose sheets both tilt by 0.5, 1, 2, 3 µm per voxel: along, across and against the shift (the scenes of cells 16 and 19, and their opposing forms) | yes |

K2, K3 and K4 come from the helper in `src/`. K0, K1, K5 and K6 are composed in my script from the builder's parts, with stream codes of their own. The arm is given the true shift as its proposal on K2 to K5, zero on K0 and K6, and the builder's `off_extrap` on K1.

**Statistics.** Nothing is sampled beyond 3.75 voxels outward.

- Five stations a side, at outward offsets of 0, 0.75, 1.75, 2.75 and 3.75 voxels, sampled as the arm samples its own.
- **The 5 x 5 cross-sheet matrix:** for each of the 25 pairs `A(-d_A)` against `B(+d_B)`, the arm's own rigid lag search: the lag, the correlation at the peak, whether the peak is on the edge of the search. The pair `(0, 0)` and the 20 asymmetric pairs are among them.
- **Inside a side:** `A(0)` against `A(-d)` and `B(0)` against `B(+d)`: lag and coherence.
- **Differenced fields:** `A(0) - A(-d_A)` against `B(+d_B) - B(0)`, in which whatever does not change with depth inside a side cancels.
- **Patches:** the target disc in four halves at three pairs.
- **The stack:** the mean over pairs of the pair's correlation at the lag `d0 + g x separation`, maximised three ways: with `g = 0` (a static shift), with `d0 = 0` (structure through zero), and free.
- **The committed arm**, called with two surrogates, the fewest its base evaluator accepts, for its lag-drop ratios and its four-pair line. With two surrogates the null can never reject, and no verdict is read anywhere in Part D. Its reason field is used for one thing: whether every gate before the null passed.

**Candidates.** Fourteen rules on these statistics. C1 to C4 exist already: the committed two-ratio rule, a two-sided form of it, the one-ratio form, and the four-pair intercept of Decision 36. C5 to C14 use the full matrix.

|  | Name in the files | Passes when |
|---|---|---|
| C1 | `C1_arm_both_ratios_below` | `r_max` below its cut |
| C2 | `C2_arm_both_ratios_within` | `r_absmax` below its cut |
| C3 | `C3_arm_first_ratio_below` | `r1` below its cut |
| C4 | `C4_arm_line_intercept_at_least` | `arm_line_d_vx` at or above its cut |
| C5 | `C5_plane25_intercept_at_least` | `pl25_d0_vx` at or above its cut |
| C6 | `C6_plane25_zero_separation_share_at_least` | `zs25` at or above its cut |
| C7 | `C7_diag5_intercept_at_least` | `d5_d0_vx` at or above its cut |
| C8 | `C8_stack25_intercept_evidence_at_least` | `st_dint` at or above its cut |
| C9 | `C9_stack25_static_minus_oblique_at_least` | `st_sv` at or above its cut |
| C10 | `C10_stack5_intercept_evidence_at_least` | `sd_dint` at or above its cut |
| C11 | `C11_cross_minus_within_drift_at_most` | `drift_excess_um_per_vx` below its cut |
| C12 | `C12_plane25_intercept_and_drift_agreement` | `pl25_d0_vx` at or above its cut and `drift_excess_um_per_vx` below its cut |
| C13 | `C13_stack25_free_intercept_at_least` | `st_free_d0_vx` at or above its cut |
| C14 | `C14_stack25_intercept_evidence_and_drift_agreement` | `st_dint` at or above its cut and `drift_excess_um_per_vx` below its cut |

The statistics, in words: `r1` and `r2` are the arm's lag-drop ratios at its first and second reduced stencil, `r_max` the larger of them, `r_absmax` the larger of their sizes. `arm_line_d_vx` is the intercept at zero separation of the arm's line through its four symmetric pairs. `pl25_d0_vx` is the same intercept from a plane through the lags of all 25 pairs, and `d5_d0_vx` from a line through the five diagonal pairs. `zs25` is the share of the lag at the mean separation that the plane leaves at zero separation. `st_dint` is what the stack gains when a lag at zero separation is allowed: the free maximum minus the maximum with `d0 = 0`; `sd_dint` is the same over the five diagonal pairs. `st_sv` is the static maximum minus the oblique one, and `st_free_d0_vx` the length of the free solution's `d0`. `drift_excess_um_per_vx` is the length of the difference between the cross-sheet slope of the lag and the slope of the lag inside a side: zero for anything that moves at one rate everywhere, and `(1 - share) x slope` for oblique shared structure alone.

**Cuts.** Every cut-point is read from the K1 rows of one half of the parents, H1 (the 16 parents with fold sign +1, a factor these planar scenes do not use), at six levels: the cut that lets at most a share of 0.10, 0.05, 0.01, 0.005, 0.001 or none of those rows pass. There are two families of cuts: one taken on all four shares, one on the shares 0.50 to 0.80 alone. I added the second before the freeze because at a share of 0.35 oblique structure alone may fall back towards unrelated sheets, which no guard of this kind can refuse and the reference's null has to. C1 to C4 also keep the cuts they have today. The two-condition candidates C12 and C14 cut `drift_excess` where 95 % of the real shifts of H1 pass it.

**How the result is read.** For each family the freeze names a primary operating point by a rule on H1 alone: among the operating points that let at most 0.5 % of the family's K1 volumes of H1 pass, the one with the largest minimum of three yields (plain shifts K2 and K3; shifts on oblique structure, K4 at a share of 0.50; mild tilts, K5 at 0.5 and 1 µm per voxel). `n17_partd_select.py`, fixed by digest in the freeze, wrote the cut-points and the two primaries before any row of the other half, H2, was gathered. H2 was then read once. The halves are replicates of one design: reading H2 with the cuts of H1 measures the chance in taking a cut from a sample. It is not a test on another kind of world.

Three outcomes were fixed for each family, judged on H2:

- **R1, a clean rule:** some operating point lets at most 3 of the 3,072 K1 volumes pass (2 of 2,304 in the second family) and at most 2 of 768 at each share, with a yield of at least 0.80 on K2 and K3, 0.50 on K4 at a share of 0.50 and 0.50 on K5 at mild tilt.
- **R2, a usable frontier:** no R1, but some operating point has a one-sided 95 % bound of at most 1 % on the rate of K1 volumes passing, with a yield of at least 0.80 on K2 and K3 and 0.50 on K5 at mild tilt.
- **R3, neither.**

In every case Part H is proposed and not run (Option A of Decision 45).

**One limit to keep in mind while reading.** A pass rate of a guard statistic over all draws of a kind is not a rate of false `SUPPORT`. A false `SUPPORT` needs the reference to sign and the guard to pass. The unconditional rate bounds the joint rate from above; the rate among signed rows can be higher than the unconditional one, and only the full arm measures it. Part D is statistics only.

### 5.3 What a ratio far below zero means (Decision 42d)

This is the statement of the freeze, written before any row existed.

The arm's ratio is `along / pred`: the part of the lag at the frozen stencil that is lost at the reduced stencil, over what a lag proportional to the stencil's span would lose. A lag that does not change gives 0, which is a static shift. A lag proportional to the span gives 1, which is shared oblique structure alone. A lag that grows when outer stations are dropped gives a negative ratio. A lag grows that way when something drifts against it: a real shift whose tilt opposes it, or a real shift on shared structure whose drift opposes it while the two peaks are merged. The ratio is then minus the drifting part of the lag over the lag itself, and it runs away as the two nearly cancel. Noise at the reduced stencil scatters the ratio to both sides, more widely the shorter the lag and the smaller `pred`. For oblique structure alone a ratio far below zero cannot come from the structure; it has to come from noise, or from the lag sitting on a chance bump of the sheet textures.

So the committed one-sided rule accepts every such row. A two-sided rule (C2) refuses them, and also refuses real shifts with an opposing tilt. The opposing scenes of K4 and K5 are in the scene list to measure both sides of that trade. The candidates C5 to C14 do not use the ratio at all. They replace it by a regression over the pairs, by a stack over the pairs, or by the agreement of the drift across sheets with the drift inside a side, and all three are symmetric in the sign of the drift.

### 5.4 The run

| Half | Units | Volumes | Scene-directions | Backend | Rows whose arm raised | Rows without a full stack | Streams with more than one volume | Core-hours | of which building | of which station lags and stacks | of which the arm | Clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 96 | 8,256 | 16,512 | rust | 0 | 0 | 0 | 16.26 | 1.14 | 6.63 | 8.49 | yes |
| H2 | 96 | 8,256 | 16,512 | rust | 0 | 0 | 0 | 16.89 | 1.19 | 6.93 | 8.77 | yes |

Both halves ran in one invocation of the driver, H1 first, on seven workers: 192 units, none raised, the backend `rust` in every unit with the `v1011` routing active, and every volume a digest of its own. H1 was gathered and the selection written at 23:26Z, while H2 was running; H2 was gathered and read at 01:51Z.

### 5.5 The reading by the rules of the freeze

The two primary operating points, as `n17_partd_select.py` fixed them from H1:

| Family | Primary operating point | Cut(s), from H1 | K1 volumes allowed on H1 | Operating points in the family | Within that bound | Rule used |
|---|---|---|---|---|---|---|
| all shares | C14 at level 0.999 | 0.01522; 0.2018 | 15 | 88 | 31 | largest min(yield_plain, yield_on_oblique, yield_tilt) within the safety bound |
| shares 0.50 to 0.80 | C14 at level 0.999 | 0.004452; 0.2018 | 11 | 88 | 31 | largest min(yield_plain, yield_on_oblique, yield_tilt) within the safety bound |

Both are the same candidate, C14: the stack has to gain at least its cut from allowing a lag at zero separation, and the drift across the sheets has to agree with the drift inside a side. On the two halves:

| Family | Half | K1 volumes passing, the family's shares | one-sided 95 % bound | K1 volumes passing at share 0.35 | yield, K2 and K3 | yield, K4 at share 0.50 | yield, K5 at slopes 0.5 and 1 |
|---|---|---|---|---|---|---|---|
| all shares | H1 | 6 of 3,072 | 0.0039 | 5 of 768 | 0.837 | 0.262 | 0.965 |
| all shares | H2 | 8 of 3,072 | 0.0047 | 7 of 768 | 0.847 | 0.257 | 0.957 |
| shares 0.50 to 0.80 | H1 | 3 of 2,304 | 0.0034 | 12 of 768 | 0.872 | 0.436 | 0.965 |
| shares 0.50 to 0.80 | H2 | 6 of 2,304 | 0.0051 | 10 of 768 | 0.878 | 0.432 | 0.957 |

| Family | Rule that applies | Operating points meeting R1 | Operating points meeting R2 |
|---|---|---|---|
| all shares | R2 | 0 | 2 |
| shares 0.50 to 0.80 | R2 | 0 | 2 |

By the rules of the freeze the reading is **R2, a usable frontier, in both families, and R1, a clean rule, in neither** (which is what prediction P17 said). None of the 172 operating points meets R1 on the second half. Two meet R2 in each family, C14 and C12 at the level 0.999; they differ only in how the lag at zero separation is measured, by the stack or by a plane through the 25 lags.

| Operating point | Cut(s), from H1 | H2: K1 volumes passing, the family's shares | H2: one-sided 95 % bound | H2: K1 volumes passing at share 0.35 | H2: yield, K2 and K3 | H2: yield, K4 at share 0.50 | H2: yield, K5 at slopes 0.5 and 1 |
|---|---|---|---|---|---|---|---|
| C12 at level 0.999 | 1.191; 0.2018 | 9 of 3,072 | 0.0051 | 8 of 768 | 0.859 | 0.119 | 0.957 |
| C14 at level 0.999 | 0.01522; 0.2018 | 8 of 3,072 | 0.0047 | 7 of 768 | 0.847 | 0.257 | 0.957 |

The primaries miss R1 on both of its sides. More oblique-alone volumes pass than it allows: 8 of 3,072 where it allows 3, and 6 of 2,304 where it allows 2. And a real shift on top of oblique structure at a share of 0.50 is kept in 395 of 1,536 = 0.257 and 663 of 1,536 = 0.432 of the scene-directions, where R1 asks for a half.

For this outcome the freeze says what follows: Part H is proposed with the family's primary, with a plain statement of how much of the real shifts on shared oblique structure is given up, and a rule of the second family is proposed only together with what it lets pass at a share of 0.35. Section 7 does that. Part H is not run, and `1069600|10696124` is not drawn.

The second half repeats the first closely. Nothing in the table of the two halves above moves by more than a few counts, so the cuts were not flattered by the half they were taken from. The halves are replicates of one design, though, and say nothing about another kind of world.

### 5.6 The primaries on the second half, in detail

Where the oblique-alone volumes that pass sit, for the primary of the family of all shares:

| H2, primary of the family all shares: no correspondence | Volumes passing in either direction (one-sided 95 % bound) |
|---|---|
| K1, all | 8 of 3,072 (0.0047) |
| K1 at share 0.35 | 7 of 768 (0.0171) |
| K1 at share 0.50 | 1 of 768 (0.0062) |
| K1 at share 0.65 | 0 of 768 (0.0039) |
| K1 at share 0.80 | 0 of 768 (0.0039) |
| K1 at slope 0.5 | 4 of 768 (0.0119) |
| K1 at slope 1 | 3 of 768 (0.0101) |
| K1 at slope 2 | 1 of 768 (0.0062) |
| K1 at slope 3 | 0 of 768 (0.0039) |
| K1, drift across | 4 of 1,536 (0.0060) |
| K1, drift along | 4 of 1,536 (0.0060) |
| K1, lattice half way | 6 of 1,536 (0.0077) |
| K1, lattice on centres | 2 of 1,536 (0.0041) |
| K1, noise correlated noise | 3 of 1,536 (0.0050) |
| K1, noise white noise | 5 of 1,536 (0.0068) |
| K1, direction `A_to_B` | 3 of 3,072 (0.0025) |
| K1, direction `B_to_A` | 5 of 3,072 (0.0034) |
| K1, family F3 | 4 of 1,024 (0.0089) |
| K1, family F4 | 4 of 1,024 (0.0089) |
| K1, family F6 | 0 of 1,024 (0.0029) |
| K1, pitch 8.64 | 5 of 1,536 (0.0068) |
| K1, pitch 9.362 | 3 of 1,536 (0.0050) |
| K1, corner contrast_0p90_noise_0p55 | 4 of 1,536 (0.0060) |
| K1, corner contrast_1p00_noise_0p40 | 4 of 1,536 (0.0060) |
| K0 unrelated sheets | 10 of 96 (0.1703) |
| K6 static common alone at share 0.35 | 2 of 96 (0.0641) |
| K6 static common alone at share 0.80 | 0 of 96 (0.0307) |

| H2, primary of the family all shares: K1 volumes passing; rows share, columns slope in µm per voxel | 0.5 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0.35 | 3 of 192 | 3 of 192 | 1 of 192 | 0 of 192 |
| 0.50 | 1 of 192 | 0 of 192 | 0 of 192 | 0 of 192 |
| 0.65 | 0 of 192 | 0 of 192 | 0 of 192 | 0 of 192 |
| 0.80 | 0 of 192 | 0 of 192 | 0 of 192 | 0 of 192 |

and what it keeps of real shifts:

| H2, primary of the family all shares: real shifts | Scene-directions passing |
|---|---|
| K2 shift alone, 15 µm | 184 of 192 = 0.958 |
| K2 shift alone, 18 µm | 182 of 192 = 0.948 |
| K3 shift beside static common | 122 of 192 = 0.635 |
| K4 shift on oblique structure, share 0.35 (along and across) | 565 of 1,536 = 0.368 |
| K4 shift on oblique structure, share 0.50 (along and across) | 395 of 1,536 = 0.257 |
| K4 shift on oblique structure, share 0.65 (along and across) | 108 of 1,536 = 0.070 |
| K4 shift on oblique structure, share 0.80 (along and across) | 2 of 1,536 = 0.001 |
| K4 at share 0.50, drift across | 38 of 768 = 0.049 |
| K4 at share 0.50, drift along | 357 of 768 = 0.465 |
| K4 at share 0.50, drift along, opposing | 3 of 768 = 0.004 |
| K5 tilted shift, slope and direction 0.5, across | 185 of 192 = 0.964 |
| K5 tilted shift, slope and direction 0.5, along | 174 of 192 = 0.906 |
| K5 tilted shift, slope and direction 0.5, along, opposing | 184 of 192 = 0.958 |
| K5 tilted shift, slope and direction 1, across | 186 of 192 = 0.969 |
| K5 tilted shift, slope and direction 1, along | 184 of 192 = 0.958 |
| K5 tilted shift, slope and direction 1, along, opposing | 189 of 192 = 0.984 |
| K5 tilted shift, slope and direction 2, across | 184 of 192 = 0.958 |
| K5 tilted shift, slope and direction 2, along | 184 of 192 = 0.958 |
| K5 tilted shift, slope and direction 2, along, opposing | 187 of 192 = 0.974 |
| K5 tilted shift, slope and direction 3, across | 188 of 192 = 0.979 |
| K5 tilted shift, slope and direction 3, along | 185 of 192 = 0.964 |
| K5 tilted shift, slope and direction 3, along, opposing | 183 of 192 = 0.953 |
| K5, all | 2,213 of 2,304 = 0.961 |
| real shifts (K2, K3, K5), half way, `A_to_B` | 680 of 720 = 0.944 |
| real shifts (K2, K3, K5), half way, `B_to_A` | 684 of 720 = 0.950 |
| real shifts (K2, K3, K5), on centres, `A_to_B` | 675 of 720 = 0.938 |
| real shifts (K2, K3, K5), on centres, `B_to_A` | 662 of 720 = 0.919 |
| real shifts (K2, K3, K5), correlated noise | 1,333 of 1,440 = 0.926 |
| real shifts (K2, K3, K5), white noise | 1,368 of 1,440 = 0.950 |
| real shifts (K2, K3, K5), F3 | 877 of 960 = 0.914 |
| real shifts (K2, K3, K5), F4 | 921 of 960 = 0.959 |
| real shifts (K2, K3, K5), F6 | 903 of 960 = 0.941 |

| H2, primary of the family all shares: K4 scene-directions passing | Slope | drift across | drift along | drift along, opposing |
|---|---|---|---|---|
| share 0.35 | 0.5 | 69 of 192 = 0.359 | 96 of 192 = 0.500 | n/a |
| share 0.35 | 1 | 24 of 192 = 0.125 | 84 of 192 = 0.438 | n/a |
| share 0.35 | 2 | 1 of 192 = 0.005 | 129 of 192 = 0.672 | n/a |
| share 0.35 | 3 | 0 of 192 = 0.000 | 162 of 192 = 0.844 | n/a |
| share 0.50 | 0.5 | 21 of 192 = 0.109 | 42 of 192 = 0.219 | 3 of 192 = 0.016 |
| share 0.50 | 1 | 15 of 192 = 0.078 | 51 of 192 = 0.266 | 0 of 192 = 0.000 |
| share 0.50 | 2 | 1 of 192 = 0.005 | 125 of 192 = 0.651 | 0 of 192 = 0.000 |
| share 0.50 | 3 | 1 of 192 = 0.005 | 139 of 192 = 0.724 | 0 of 192 = 0.000 |
| share 0.65 | 0.5 | 1 of 192 = 0.005 | 4 of 192 = 0.021 | n/a |
| share 0.65 | 1 | 0 of 192 = 0.000 | 10 of 192 = 0.052 | n/a |
| share 0.65 | 2 | 0 of 192 = 0.000 | 29 of 192 = 0.151 | n/a |
| share 0.65 | 3 | 0 of 192 = 0.000 | 64 of 192 = 0.333 | n/a |
| share 0.80 | 0.5 | 0 of 192 = 0.000 | 0 of 192 = 0.000 | n/a |
| share 0.80 | 1 | 0 of 192 = 0.000 | 0 of 192 = 0.000 | n/a |
| share 0.80 | 2 | 0 of 192 = 0.000 | 0 of 192 = 0.000 | n/a |
| share 0.80 | 3 | 0 of 192 = 0.000 | 2 of 192 = 0.010 | n/a |

**What passes of oblique structure alone.** The eight volumes sit where the two conditions are weakest. Seven are at a share of 0.35, one at 0.50 and none at 0.65 or 0.80; seven are at slopes of 0.5 and 1 µm per voxel. A small slope leaves the second condition nothing to see, because the drift across the sheets and the drift inside a side are both small. At a low share the shared texture is weak, the two sheets are close to unrelated, and the stack finds a chance peak away from zero, as it does for unrelated sheets (K0, where 10 of 96 volumes pass). Refusing those is the business of the reference's null, which Part D does not run. The passes are spread evenly over lattice position, noise model, direction, family, pitch and corner; the guard shows nothing like the swing of Decision 43.

**What is kept of real shifts.** Static shifts pass in 0.958 and 0.948 of the scene-directions. A tilt costs nothing: at every slope from 0.5 to 3 µm per voxel, along the shift, across it and against it, between 0.906 and 0.984 pass. This is the cost of tilt that clause (b) of Decision 42 asks for, and it is the largest difference to the committed lag test, which lets 0.047 of the tilted shifts pass at 1 µm per voxel along the shift and none at 2 (section 6.6).

Two kinds of real shift are given up in part:

- **A shift beside static shared structure (K3): 0.635 pass.** The static structure sits at lag zero and competes with the sheets' own texture at the shift, so the stack gains less from a lag at zero separation, and in a third of the scenes less than the cut. Schedule B has this kind as cell 15, with a stop rule of its own (sections 6.6 and 6.7).
- **A shift on top of oblique shared structure (K4): 0.368, 0.257, 0.070 and 0.001 at shares of 0.35, 0.50, 0.65 and 0.80.** At a share of 0.50 it is 0.465 where the structure drifts along the shift, 0.049 where it drifts across it and 0.004 where it drifts against it. The more of the texture the sheets share, the less of it carries the shift. From a share of 0.65 on, this guard does not find the shift under the structure.

**The second family** has its first cut at 0.0045 where the first family has 0.0152, and the same second cut. It keeps more: 0.729 on K3, and on K4 0.407, 0.432, 0.276 and 0.081 by share. It lets more pass: 16 of 3,072 oblique-alone volumes, 10 of them at a share of 0.35, 5 at 0.50 and 1 at 0.65. Its tables are in `NOTE017_RESULTS.md`, section 3.2.

**Among the rows the reference could sign** the count is smaller than all of this, and section 6.2 has it: on the second half no oblique-alone scene-direction that passed every gate before the null passes either primary (0 of 467 for each of the two).

### 5.7 The frontier (Decision 42b)

Every operating point on both halves is in `NOTE017_RESULTS.md` (section 3.3). Here are the fixed cuts and, for each candidate, the levels 0.99 and 0.999; I fixed that choice of rows before the second half was read. Family of all shares:

| Operating point | Cut(s), from H1 | H1: K1 volumes passing, the family's shares | H2: K1 volumes passing, the family's shares | H2: one-sided 95 % bound | H2: K1 volumes passing at share 0.35 | H2: yield, K2 and K3 | H2: yield, K4 at share 0.50 | H2: yield, K5 at slopes 0.5 and 1 |
|---|---|---|---|---|---|---|---|---|
| C1 at level 0.99 | -0.5405 | 26 of 3,072 | 23 of 3,072 | 0.0106 | 17 of 768 | 0.002 | 0.003 | 0.092 |
| C1 at level 0.999 | -10.86 | 2 of 3,072 | 0 of 3,072 | 0.0010 | 0 of 768 | 0.000 | 0.000 | 0.000 |
| C1, fixed cut | 0.25 | 149 of 3,072 | 157 of 3,072 | 0.0581 | 107 of 768 | 0.642 | 0.179 | 0.532 |
| C2 at level 0.99 | 0.07783 | 28 of 3,072 | 36 of 3,072 | 0.0155 | 30 of 768 | 0.365 | 0.027 | 0.084 |
| C2 at level 0.999 | 0.02701 | 2 of 3,072 | 7 of 3,072 | 0.0043 | 6 of 768 | 0.104 | 0.004 | 0.023 |
| C2, fixed cut | 0.25 | 92 of 3,072 | 110 of 3,072 | 0.0418 | 75 of 768 | 0.628 | 0.158 | 0.363 |
| C3 at level 0.99 | -1.092 | 28 of 3,072 | 28 of 3,072 | 0.0125 | 22 of 768 | 0.002 | 0.002 | 0.000 |
| C3 at level 0.999 | -12.89 | 3 of 3,072 | 0 of 3,072 | 0.0010 | 0 of 768 | 0.000 | 0.000 | 0.000 |
| C3, fixed cut | 0.25 | 253 of 3,072 | 240 of 3,072 | 0.0866 | 150 of 768 | 0.705 | 0.232 | 0.573 |
| C4 at level 0.99 | 11.24 | 58 of 3,072 | 55 of 3,072 | 0.0224 | 48 of 768 | 0.000 | 0.000 | 0.000 |
| C4 at level 0.999 | 19.11 | 5 of 3,072 | 4 of 3,072 | 0.0030 | 3 of 768 | 0.000 | 0.000 | 0.000 |
| C4, fixed cut | 1 | 464 of 3,072 | 440 of 3,072 | 0.1540 | 336 of 768 | 0.977 | 0.596 | 1.000 |
| C5 at level 0.99 | 6.155 | 57 of 3,072 | 42 of 3,072 | 0.0177 | 36 of 768 | 0.000 | 0.000 | 0.000 |
| C5 at level 0.999 | 10.83 | 6 of 3,072 | 1 of 3,072 | 0.0015 | 1 of 768 | 0.000 | 0.000 | 0.000 |
| C6 at level 0.99 | 2.358 | 58 of 3,072 | 42 of 3,072 | 0.0177 | 36 of 768 | 0.000 | 0.001 | 0.000 |
| C6 at level 0.999 | 7.67 | 6 of 3,072 | 2 of 3,072 | 0.0021 | 1 of 768 | 0.000 | 0.000 | 0.000 |
| C7 at level 0.99 | 6.223 | 55 of 3,072 | 37 of 3,072 | 0.0158 | 32 of 768 | 0.000 | 0.000 | 0.000 |
| C7 at level 0.999 | 11.83 | 6 of 3,072 | 2 of 3,072 | 0.0021 | 2 of 768 | 0.000 | 0.000 | 0.000 |
| C8 at level 0.99 | 0.07918 | 54 of 3,072 | 49 of 3,072 | 0.0202 | 46 of 768 | 0.384 | 0.001 | 0.770 |
| C8 at level 0.999 | 0.1732 | 5 of 3,072 | 9 of 3,072 | 0.0051 | 8 of 768 | 0.012 | 0.000 | 0.015 |
| C9 at level 0.99 | 0.07534 | 54 of 3,072 | 54 of 3,072 | 0.0220 | 51 of 768 | 0.408 | 0.003 | 0.722 |
| C9 at level 0.999 | 0.1727 | 5 of 3,072 | 8 of 3,072 | 0.0047 | 7 of 768 | 0.012 | 0.000 | 0.008 |
| C10 at level 0.99 | 0.08904 | 51 of 3,072 | 47 of 3,072 | 0.0195 | 44 of 768 | 0.620 | 0.012 | 0.957 |
| C10 at level 0.999 | 0.1725 | 5 of 3,072 | 9 of 3,072 | 0.0051 | 8 of 768 | 0.227 | 0.000 | 0.511 |
| C11 at level 0.99 | 0.04122 | 52 of 3,072 | 54 of 3,072 | 0.0220 | 2 of 768 | 0.174 | 0.055 | 0.159 |
| C11 at level 0.999 | 0.01149 | 5 of 3,072 | 6 of 3,072 | 0.0039 | 0 of 768 | 0.014 | 0.001 | 0.010 |
| C12 at level 0.99 | 0.4564; 0.2018 | 48 of 3,072 | 50 of 3,072 | 0.0206 | 28 of 768 | 0.880 | 0.459 | 0.957 |
| C12 at level 0.999 | 1.191; 0.2018 | 6 of 3,072 | 9 of 3,072 | 0.0051 | 8 of 768 | 0.859 | 0.119 | 0.957 |
| C13 at level 0.99 | 7.364 | 52 of 3,072 | 59 of 3,072 | 0.0238 | 48 of 768 | 0.000 | 0.000 | 0.000 |
| C13 at level 0.999 | 9.746 | 6 of 3,072 | 4 of 3,072 | 0.0030 | 4 of 768 | 0.000 | 0.000 | 0.000 |
| C14 at level 0.99 | 0.002561; 0.2018 | 49 of 3,072 | 45 of 3,072 | 0.0187 | 23 of 768 | 0.880 | 0.461 | 0.957 |
| C14 at level 0.999 | 0.01522; 0.2018 | 6 of 3,072 | 8 of 3,072 | 0.0047 | 7 of 768 | 0.847 | 0.257 | 0.957 |

Family of the shares 0.50 to 0.80, where the third column of counts shows what the same rule lets pass at a share of 0.35:

| Operating point | Cut(s), from H1 | H1: K1 volumes passing, the family's shares | H2: K1 volumes passing, the family's shares | H2: one-sided 95 % bound | H2: K1 volumes passing at share 0.35 | H2: yield, K2 and K3 | H2: yield, K4 at share 0.50 | H2: yield, K5 at slopes 0.5 and 1 |
|---|---|---|---|---|---|---|---|---|
| C1 at level 0.99 | -0.2073 | 19 of 2,304 | 10 of 2,304 | 0.0074 | 26 of 768 | 0.009 | 0.011 | 0.168 |
| C1 at level 0.999 | -2.981 | 2 of 2,304 | 2 of 2,304 | 0.0027 | 5 of 768 | 0.000 | 0.001 | 0.000 |
| C1, fixed cut | 0.25 | 50 of 2,304 | 50 of 2,304 | 0.0274 | 107 of 768 | 0.642 | 0.179 | 0.532 |
| C2 at level 0.99 | 0.2175 | 19 of 2,304 | 27 of 2,304 | 0.0161 | 63 of 768 | 0.611 | 0.133 | 0.309 |
| C2 at level 0.999 | 0.04454 | 2 of 2,304 | 3 of 2,304 | 0.0034 | 13 of 768 | 0.200 | 0.011 | 0.047 |
| C2, fixed cut | 0.25 | 25 of 2,304 | 35 of 2,304 | 0.0201 | 75 of 768 | 0.628 | 0.158 | 0.363 |
| C3 at level 0.99 | -0.6429 | 19 of 2,304 | 10 of 2,304 | 0.0074 | 30 of 768 | 0.005 | 0.007 | 0.082 |
| C3 at level 0.999 | -4.66 | 2 of 2,304 | 3 of 2,304 | 0.0034 | 5 of 768 | 0.000 | 0.002 | 0.000 |
| C3, fixed cut | 0.25 | 99 of 2,304 | 90 of 2,304 | 0.0464 | 150 of 768 | 0.705 | 0.232 | 0.573 |
| C4 at level 0.99 | 4.992 | 39 of 2,304 | 33 of 2,304 | 0.0191 | 173 of 768 | 0.000 | 0.007 | 0.000 |
| C4 at level 0.999 | 14.45 | 4 of 2,304 | 4 of 2,304 | 0.0040 | 19 of 768 | 0.000 | 0.000 | 0.000 |
| C4, fixed cut | 1 | 133 of 2,304 | 104 of 2,304 | 0.0529 | 336 of 768 | 0.977 | 0.596 | 1.000 |
| C5 at level 0.99 | 2.215 | 38 of 2,304 | 29 of 2,304 | 0.0171 | 178 of 768 | 0.003 | 0.024 | 0.010 |
| C5 at level 0.999 | 7.505 | 4 of 2,304 | 4 of 2,304 | 0.0040 | 19 of 768 | 0.000 | 0.000 | 0.000 |
| C6 at level 0.99 | 1.212 | 38 of 2,304 | 24 of 2,304 | 0.0146 | 85 of 768 | 0.000 | 0.015 | 0.202 |
| C6 at level 0.999 | 3.127 | 4 of 2,304 | 5 of 2,304 | 0.0046 | 15 of 768 | 0.000 | 0.001 | 0.000 |
| C7 at level 0.99 | 1.802 | 38 of 2,304 | 30 of 2,304 | 0.0176 | 194 of 768 | 0.380 | 0.055 | 0.970 |
| C7 at level 0.999 | 7.317 | 4 of 2,304 | 3 of 2,304 | 0.0034 | 20 of 768 | 0.000 | 0.000 | 0.000 |
| C8 at level 0.99 | 0.007667 | 38 of 2,304 | 41 of 2,304 | 0.0230 | 183 of 768 | 0.967 | 0.694 | 1.000 |
| C8 at level 0.999 | 0.06253 | 4 of 2,304 | 7 of 2,304 | 0.0057 | 74 of 768 | 0.512 | 0.005 | 0.898 |
| C9 at level 0.99 | 0.002011 | 38 of 2,304 | 37 of 2,304 | 0.0211 | 181 of 768 | 0.993 | 0.618 | 1.000 |
| C9 at level 0.999 | 0.05289 | 4 of 2,304 | 7 of 2,304 | 0.0057 | 79 of 768 | 0.604 | 0.014 | 0.909 |
| C10 at level 0.99 | 0.01271 | 37 of 2,304 | 37 of 2,304 | 0.0211 | 186 of 768 | 0.970 | 0.700 | 1.000 |
| C10 at level 0.999 | 0.07153 | 4 of 2,304 | 4 of 2,304 | 0.0040 | 62 of 768 | 0.705 | 0.039 | 0.987 |
| C11 at level 0.99 | 0.03578 | 38 of 2,304 | 45 of 2,304 | 0.0250 | 1 of 768 | 0.139 | 0.040 | 0.120 |
| C11 at level 0.999 | 0.00992 | 3 of 2,304 | 5 of 2,304 | 0.0046 | 0 of 768 | 0.010 | 0.001 | 0.007 |
| C12 at level 0.99 | 0.3949; 0.2018 | 33 of 2,304 | 31 of 2,304 | 0.0181 | 32 of 768 | 0.880 | 0.471 | 0.957 |
| C12 at level 0.999 | 0.7303; 0.2018 | 3 of 2,304 | 5 of 2,304 | 0.0046 | 13 of 768 | 0.877 | 0.371 | 0.957 |
| C13 at level 0.99 | 0.946 | 37 of 2,304 | 45 of 2,304 | 0.0250 | 206 of 768 | 0.972 | 0.549 | 1.000 |
| C13 at level 0.999 | 7.364 | 4 of 2,304 | 11 of 2,304 | 0.0079 | 48 of 768 | 0.000 | 0.000 | 0.000 |
| C14 at level 0.99 | 0.002209; 0.2018 | 35 of 2,304 | 28 of 2,304 | 0.0166 | 28 of 768 | 0.880 | 0.466 | 0.957 |
| C14 at level 0.999 | 0.004452; 0.2018 | 3 of 2,304 | 6 of 2,304 | 0.0051 | 10 of 768 | 0.878 | 0.432 | 0.957 |

Three things stand out.

**The committed lag test has no operating point here.** At its limit of 0.25 (C1, fixed cut) it lets 157 of 3,072 oblique-alone volumes pass in a direction, 50 of 2,304 at shares of 0.50 and more and 107 of 768 at 0.35. It keeps 0.642 of the plain shifts, 0.179 of the shifts on oblique structure and 0.532 of the mildly tilted ones. A lower limit does not repair it. To let fewer than one oblique-alone volume in a hundred pass, the cut has to go below -0.5, and there 0.002 of the plain shifts pass. The two-sided form (C2) and the first ratio alone (C3) are no better. This is the answer of fresh worlds to clause (c): a limit of 0.125, or any other, would not have been a repair.

**An intercept alone is not enough, however it is measured.** The four-pair line with a cut of one voxel on its intercept (C4, the challenger that Decision 36 named) lets 440 of 3,072 pass. With 25 pairs in place of four, read by a plane (C5), by a line through the diagonal (C7) or by the stack (C8, C10, C13), a cut that is safe at all shares lies above what a real shift of 15 or 18 µm shows. Within the shares 0.50 to 0.80 the stack alone does better: C8 and C10 at the level 0.99 keep 0.967 and 0.970 of the plain shifts and 0.694 and 0.700 of the shifts on oblique structure. But they let 41 and 37 of 2,304 oblique-alone volumes pass there, and 183 and 186 of 768 at a share of 0.35.

**The two conditions together are the only candidates with a usable point.** Asking in addition that the drift across the sheets agrees with the drift inside a side brings the count at a share of 0.35 from 186 of 768 down to 10 (C10 at 0.99 against C14 at 0.999, second family). The price is about a tenth of the plain shifts (0.970 to 0.878) and more than a third of the shifts on oblique structure (0.700 to 0.432).

The 25 pairs are no better than the 5 on the diagonal (C8 against C10, and prediction P4): the lag depends on the two offsets through their sum, as the matrices of the next section show. The asymmetric pairs you asked for are measured, and they add no information in these worlds.

### 5.8 What the envelope shows: matrices, coherence inside a side, ratios

All 86 scenes have their 5 × 5 matrices of lags and of correlations in `NOTE017_RESULTS.md` (section 3.8). Four of them say most of what the envelope holds. The rows are the outward offset of side A and the columns that of side B, in voxels; the entry is the median lag in µm over the 384 scene-directions of the scene in both halves (no cut-point is involved, so the halves are pooled). I fixed the choice of these four, and of the rows of the two tables after them, before the second half was read.

A static shift of 18 µm:

| Median lag along the built shift, µm: K2_shift_alone, 18 um (384 scene-directions); rows d_A, columns d_B, voxels | 0 | 0.75 | 1.75 | 2.75 | 3.75 |
|---|---|---|---|---|---|
| 0 | 17.77 | 17.89 | 17.88 | 17.87 | 17.90 |
| 0.75 | 17.91 | 18.01 | 18.00 | 17.99 | 18.02 |
| 1.75 | 17.83 | 17.97 | 17.99 | 18.00 | 18.02 |
| 2.75 | 17.87 | 18.01 | 18.00 | 17.98 | 18.02 |
| 3.75 | 17.89 | 18.03 | 18.01 | 18.01 | 18.05 |

Oblique shared structure alone, at a share of 0.50 and 2 µm per voxel along the chart:

| Median lag along the built drift, µm: K1_oblique_alone, share 0.50, slope 2, along (384 scene-directions); rows d_A, columns d_B, voxels | 0 | 0.75 | 1.75 | 2.75 | 3.75 |
|---|---|---|---|---|---|
| 0 | 4.55 | 6.26 | 8.32 | 10.27 | 12.15 |
| 0.75 | 6.19 | 7.91 | 10.04 | 12.00 | 14.09 |
| 1.75 | 8.26 | 10.02 | 12.17 | 14.21 | 16.36 |
| 2.75 | 10.31 | 12.06 | 14.23 | 16.35 | 18.23 |
| 3.75 | 12.25 | 14.10 | 16.33 | 18.32 | 20.04 |

The same structure with a shift of 18 µm of the sheets' own texture on top:

| Median lag along the built shift, µm: K4_shift_on_oblique, share 0.50, slope 2, along (384 scene-directions); rows d_A, columns d_B, voxels | 0 | 0.75 | 1.75 | 2.75 | 3.75 |
|---|---|---|---|---|---|
| 0 | 11.24 | 12.43 | 13.34 | 14.24 | 15.15 |
| 0.75 | 12.41 | 13.40 | 14.27 | 15.14 | 16.05 |
| 1.75 | 13.32 | 14.30 | 15.24 | 16.18 | 17.04 |
| 2.75 | 14.24 | 15.18 | 16.15 | 17.08 | 18.00 |
| 3.75 | 15.21 | 16.10 | 17.05 | 18.01 | 18.93 |

A real shift of 18 µm on sheets tilted by 2 µm per voxel:

| Median lag along the built shift, µm: K5_tilted_shift, slope 2, along (384 scene-directions); rows d_A, columns d_B, voxels | 0 | 0.75 | 1.75 | 2.75 | 3.75 |
|---|---|---|---|---|---|
| 0 | 22.65 | 24.29 | 26.40 | 28.42 | 30.35 |
| 0.75 | 24.31 | 25.92 | 28.01 | 30.04 | 31.96 |
| 1.75 | 26.40 | 27.99 | 30.08 | 32.12 | 34.05 |
| 2.75 | 28.39 | 30.02 | 32.08 | 34.12 | 36.08 |
| 3.75 | 30.34 | 31.96 | 34.04 | 36.08 | 38.02 |

Read together, the four say what the envelope can and cannot tell.

- **A static shift is flat.** Every pair shows the built 18 µm to within a quarter of a micrometre.
- **Oblique structure alone is a ramp through zero.** The lag is the slope times the separation of the two stations: 2.5 voxels at the central pair, 10 at the outermost. At the outermost pair it reads 20 µm, more than the real shift of the first matrix. No single pair, and no outer pair in particular, can tell it from a shift; the lag at the central pair is a quarter of that, and the line through all of them passes close to zero at zero separation.
- **A tilted real shift is the same ramp on top of the shift.** It gains the same 2 µm per voxel and starts from 18.
- **A shift on shared oblique structure lies between the two.** Half of the texture carries the shift and does not move, and half moves without it. The peaks merge: the matrix gains about 1 µm per voxel and points to about 9 µm at zero separation. It looks like a real shift half as long on sheets tilted half as much.
- **Every matrix is symmetric.** The entry depends on the sum of the two offsets, so the pairs that step out on one side only add no information that the diagonal lacks.

**Inside a side and across the sheets.** Medians by scene:

| Scenes (medians over scene-directions) | Scene-directions | correlation at the central pair | lag gained per voxel of separation, µm (`pl25_g`) | drift inside a side, µm per voxel (`w_drift`) | their difference (`drift_excess`) | lag at zero separation, voxels (`pl25_d0`) | `st_dint` | coherence inside a side at 3.75 voxels |
|---|---|---|---|---|---|---|---|---|
| K2, static shift of 18 µm | 384 | 0.893 | 0.08 | 0.11 | 0.068 | 1.99 | 0.1052 | 0.899 |
| K3, shift beside static common structure | 384 | 0.673 | 0.17 | 0.12 | 0.130 | 1.55 | 0.0289 | 0.901 |
| K5, tilted shift, 1 µm per voxel, along | 384 | 0.891 | 1.03 | 1.08 | 0.080 | 1.97 | 0.1014 | 0.896 |
| K5, 2, along | 384 | 0.888 | 2.05 | 2.04 | 0.071 | 1.97 | 0.0974 | 0.897 |
| K5, 2, across | 384 | 0.891 | 2.02 | 2.00 | 0.071 | 2.00 | 0.0939 | 0.901 |
| K5, 2, opposing the shift | 384 | 0.894 | 1.98 | 1.96 | 0.070 | 1.99 | 0.1030 | 0.901 |
| K1, oblique alone, share 0.35, 2 µm per voxel, along | 384 | 0.378 | 2.07 | 0.80 | 1.333 | 0.52 | 0.0022 | 0.844 |
| K1, share 0.50, 0.5, along | 384 | 0.498 | 0.53 | 0.29 | 0.268 | 0.24 | 0.0007 | 0.898 |
| K1, share 0.50, 2, along | 384 | 0.486 | 2.05 | 1.10 | 0.986 | 0.31 | 0.0011 | 0.840 |
| K1, share 0.50, 2, across | 384 | 0.487 | 2.05 | 1.06 | 0.992 | 0.32 | 0.0014 | 0.839 |
| K1, share 0.80, 2, along | 384 | 0.730 | 2.03 | 1.64 | 0.414 | 0.15 | 0.0005 | 0.860 |
| K4, shift on oblique, share 0.50, 2, along | 384 | 0.750 | 1.01 | 1.09 | 0.110 | 1.03 | 0.0229 | 0.842 |
| K4, share 0.50, 2, across | 384 | 0.634 | 1.45 | 1.09 | 1.075 | 1.06 | 0.0101 | 0.841 |
| K4, share 0.50, 2, opposing the shift | 384 | 0.560 | 1.97 | 1.04 | 1.625 | 1.24 | 0.0058 | 0.839 |
| K6, static common structure alone, share 0.35 | 384 | 0.386 | 0.30 | 0.10 | 0.298 | 0.40 | 0.0013 | 0.901 |
| K0, unrelated sheets | 384 | 0.255 | 1.45 | 0.12 | 1.467 | 4.58 | 0.0776 | 0.899 |

Two columns carry the second condition of the guard. Across the sheets, oblique structure gains its built slope whatever its share: 2.05 µm per voxel at a share of 0.50, 2.03 at 0.80. Inside a side it does not, because a side also holds texture of its own that stays where it is: the drift inside a side is 1.10 at a share of 0.50 and 1.64 at 0.80, close to the share times the slope. On tilted sheets everything in a side moves, and the two agree: 2.05 against 2.04. The difference of the two is what C11, C12 and C14 cut on. It is large where the share is low and vanishes as the share goes to one, which is why this condition cannot stand alone, and why the two conditions fail at opposite ends: the stack at low shares, the drift at high shares and small slopes.

For a shift on oblique structure that drifts along the shift, the two drifts happen to agree (1.01 against 1.09), and the guard keeps about half of those scenes. Where the structure drifts across the shift or against it they do not (a difference of 1.08 and 1.63), and almost none pass.

The coherence inside a side, over 3.75 voxels, is 0.90 where nothing moves and 0.84 where shared structure drifts at 2 µm per voxel. It is that high by construction: the builder gives a side one texture through its depth. Section 7.5 comes back to this.

The local consistency that Decision 42 names is measured by cutting the target disc into four halves at three pairs and taking the spread of their lags (`hx_spread`; `NOTE017_RESULTS.md`, section 3.5). No candidate uses it, so it has no operating point and no reading by the freeze; I report its distribution only. At the central pair the median spread is 1.3 µm for a static shift and for a tilted one, and 2.6, 3.7, 5.9 and 23 µm for oblique structure alone at shares of 0.80, 0.65, 0.50 and 0.35. So it carries information, and it overlaps: the 95th percentile of a real shift is 2.9 µm, above the median of oblique structure at a share of 0.80, and a shift beside static shared structure has a median of 5.0 µm. It would not stand alone, and as a third condition it would cost the kinds of shift that are already given up in part. Whether it adds anything to the two conditions I cannot say from these tables.

**The ratios of the arm, and clause (d) of Decision 42.**

| Scenes | First ratio formed, of scene-directions | 5th percentile | median | 95th percentile | first ratio below -0.25 | both ratios below 0.25 (the committed rule), of rows with both | both within 0.25 of zero (two-sided) |
|---|---|---|---|---|---|---|---|
| K2, static shift of 18 µm | 288 of 384 | -0.12 | 0.00 | 0.12 | 0 of 288 = 0.000 | 267 of 267 = 1.000 | 266 of 267 = 0.996 |
| K3, shift beside static common structure | 279 of 384 | -0.24 | 0.01 | 0.43 | 12 of 279 = 0.043 | 226 of 267 = 0.846 | 205 of 267 = 0.768 |
| K5, tilted shift, drift along the shift, 0.5 µm per voxel | 271 of 384 | 0.09 | 0.17 | 0.27 | 0 of 271 = 0.000 | 237 of 259 = 0.915 | 237 of 259 = 0.915 |
| the same, 1 | 228 of 384 | 0.24 | 0.31 | 0.37 | 0 of 228 = 0.000 | 12 of 216 = 0.056 | 12 of 216 = 0.056 |
| the same, 2 | 52 of 384 | 0.40 | 0.46 | 0.54 | 0 of 52 = 0.000 | 0 of 50 = 0.000 | 0 of 50 = 0.000 |
| the same, 3 | 11 of 384 | 0.53 | 0.57 | 0.64 | 0 of 11 = 0.000 | 0 of 9 = 0.000 | 0 of 9 = 0.000 |
| K5, tilted shift, drift opposing the shift, 0.5 µm per voxel | 271 of 384 | -0.38 | -0.26 | -0.15 | 149 of 271 = 0.550 | 256 of 256 = 1.000 | 84 of 256 = 0.328 |
| the same, 1 | 242 of 384 | -0.96 | -0.73 | -0.56 | 241 of 242 = 0.996 | 230 of 230 = 1.000 | 0 of 230 = 0.000 |
| the same, 2 | 54 of 384 | -6.55 | -4.68 | -3.56 | 54 of 54 = 1.000 | 51 of 51 = 1.000 | 0 of 51 = 0.000 |
| the same, 3 | 2 of 384 | 3.91 | 4.65 | 5.39 | 0 of 2 = 0.000 | 0 of 1 = 0.000 | 0 of 1 = 0.000 |
| K1, oblique alone, share 0.50, along, 0.5 µm per voxel | 276 of 384 | -0.23 | 0.75 | 2.11 | 13 of 276 = 0.047 | 37 of 263 = 0.141 | 17 of 263 = 0.065 |
| the same, 1 | 260 of 384 | 0.30 | 0.96 | 2.23 | 2 of 260 = 0.008 | 8 of 243 = 0.033 | 6 of 243 = 0.025 |
| the same, 2 | 183 of 384 | 0.41 | 0.93 | 1.51 | 1 of 183 = 0.005 | 3 of 174 = 0.017 | 3 of 174 = 0.017 |
| the same, 3 | 86 of 384 | 0.57 | 0.96 | 1.46 | 1 of 86 = 0.012 | 1 of 81 = 0.012 | 0 of 81 = 0.000 |
| K1, every share, slope and direction | 6,145 of 12,288 | -0.03 | 0.94 | 1.94 | 154 of 6,145 = 0.025 | 371 of 5,770 = 0.064 | 227 of 5,770 = 0.039 |
| K6, static common structure alone, share 0.35 | 251 of 384 | -2.70 | 0.04 | 2.85 | 90 of 251 = 0.359 | 122 of 233 = 0.524 | 36 of 233 = 0.155 |
| K0, unrelated sheets | 167 of 384 | -0.31 | 0.00 | 3.67 | 13 of 167 = 0.078 | 109 of 146 = 0.747 | 96 of 146 = 0.658 |

The freeze said before any row existed what the ratio is (section 5.3): zero for a lag that does not change with the stencil, one for a lag proportional to the span, negative where something drifts against the lag. The table bears that out and puts numbers on it.

- **A static shift:** median 0.00, with nine tenths of the ratios between -0.12 and 0.12. None is below -0.25.
- **Oblique structure alone:** median 0.94 over all shares, slopes and directions, and a wide scatter around it. 371 of the 5,770 rows with both ratios pass the committed rule; they are its lower tail.
- **A real shift on tilted sheets, tilt along the shift:** 0.17, 0.31, 0.46 and 0.57 at 0.5, 1, 2 and 3 µm per voxel. The medians follow gL / (s + gL), with s the shift of 18 µm, g the tilt and L a span of about 7.5 voxels, which I fitted to these medians and did not derive. The committed rule lets 0.915 of these rows pass at 0.5 µm per voxel, 0.056 at 1 and none beyond.
- **The same with the tilt against the shift:** -0.26, -0.73 and -4.68 at 0.5, 1 and 2, as the same expression gives for a negative g. At 3 its denominator changes sign, and the two ratios that form are large and positive.

So a ratio far below zero stands for one of two things. Where the two sheets correspond, something drifts against the lag: a tilt that opposes the shift, or shared structure that drifts against it. Where they do not correspond, it is the quotient of two small noisy numbers (static shared structure alone: 0.359 of the first ratios are below -0.25). It is not a signature of oblique structure alone, whose ratio is near one whatever the sign of its drift; there 0.025 of the first ratios fall below -0.25, by scatter. In the committed rows of Stage 3 the same reading holds (section 6.1).

What follows for a rule:

1. **The committed rule is one-sided, and of the two that is the better form.** A two-sided rule refuses the tilted shifts whose tilt opposes them (it keeps 0.328 of them at 0.5 µm per voxel and none at 1 and 2), and 227 of the 5,770 oblique-alone rows still pass it.
2. **Neither form is a repair, because the fault is on the positive side.** A real shift on sheets tilted along it has a ratio as large as oblique structure has, and no limit separates the two.
3. **The candidates I carry forward do not use the ratio.** Their first condition is one-sided on purpose: it asks for evidence of a lag at zero separation. Their second is the absolute difference of two drifts, which is symmetric in the sign of the drift. The yields of section 5.6 show the consequence: tilted shifts pass at the same rate along the shift, across it and against it.

### 5.9 Lattice position, direction and noise model

| Lattice position, direction, noise model | Kind | Scene-directions | Every gate before the null passed | Anchor stage reached | median `x_corr00` | median `pl25_d0_vx` | median `st_dint` |
|---|---|---|---|---|---|---|---|
| half way, `A_to_B`, correlated noise | K1 oblique structure alone | 1,536 | 31 | 240 | 0.553 | 0.255 | 0.0009 |
| half way, `A_to_B`, correlated noise | K2 real shift alone | 96 | 28 | 29 | 0.887 | 1.808 | 0.0792 |
| half way, `A_to_B`, correlated noise | K4 shift on oblique structure | 1,728 | 142 | 275 | 0.716 | 0.793 | 0.0076 |
| half way, `A_to_B`, correlated noise | K5 tilted shift | 576 | 48 | 50 | 0.885 | 1.979 | 0.0895 |
| half way, `A_to_B`, white noise | K1 oblique structure alone | 1,536 | 59 | 671 | 0.589 | 0.228 | 0.0007 |
| half way, `A_to_B`, white noise | K2 real shift alone | 96 | 89 | 89 | 0.943 | 1.761 | 0.0783 |
| half way, `A_to_B`, white noise | K4 shift on oblique structure | 1,728 | 536 | 785 | 0.763 | 0.741 | 0.0070 |
| half way, `A_to_B`, white noise | K5 tilted shift | 576 | 188 | 190 | 0.942 | 1.978 | 0.0969 |
| half way, `B_to_A`, correlated noise | K1 oblique structure alone | 1,536 | 176 | 1,021 | 0.550 | 0.259 | 0.0009 |
| half way, `B_to_A`, correlated noise | K2 real shift alone | 96 | 68 | 78 | 0.882 | 1.789 | 0.0798 |
| half way, `B_to_A`, correlated noise | K4 shift on oblique structure | 1,728 | 487 | 1,146 | 0.712 | 0.783 | 0.0072 |
| half way, `B_to_A`, correlated noise | K5 tilted shift | 576 | 227 | 275 | 0.879 | 1.979 | 0.0901 |
| half way, `B_to_A`, white noise | K1 oblique structure alone | 1,536 | 240 | 1,242 | 0.580 | 0.224 | 0.0007 |
| half way, `B_to_A`, white noise | K2 real shift alone | 96 | 94 | 96 | 0.937 | 1.770 | 0.0790 |
| half way, `B_to_A`, white noise | K4 shift on oblique structure | 1,728 | 865 | 1,467 | 0.756 | 0.757 | 0.0067 |
| half way, `B_to_A`, white noise | K5 tilted shift | 576 | 324 | 343 | 0.935 | 1.972 | 0.0973 |
| on centres, `A_to_B`, correlated noise | K1 oblique structure alone | 1,536 | 116 | 845 | 0.532 | 0.228 | 0.0008 |
| on centres, `A_to_B`, correlated noise | K2 real shift alone | 96 | 70 | 74 | 0.851 | 1.825 | 0.0898 |
| on centres, `A_to_B`, correlated noise | K4 shift on oblique structure | 1,728 | 456 | 937 | 0.670 | 0.708 | 0.0065 |
| on centres, `A_to_B`, correlated noise | K5 tilted shift | 576 | 225 | 244 | 0.856 | 1.988 | 0.1019 |
| on centres, `A_to_B`, white noise | K1 oblique structure alone | 1,536 | 208 | 1,238 | 0.552 | 0.190 | 0.0006 |
| on centres, `A_to_B`, white noise | K2 real shift alone | 96 | 94 | 96 | 0.891 | 1.804 | 0.0924 |
| on centres, `A_to_B`, white noise | K4 shift on oblique structure | 1,728 | 943 | 1,474 | 0.698 | 0.702 | 0.0068 |
| on centres, `A_to_B`, white noise | K5 tilted shift | 576 | 322 | 334 | 0.891 | 1.982 | 0.1091 |
| on centres, `B_to_A`, correlated noise | K1 oblique structure alone | 1,536 | 50 | 478 | 0.540 | 0.224 | 0.0008 |
| on centres, `B_to_A`, correlated noise | K2 real shift alone | 96 | 42 | 44 | 0.868 | 1.809 | 0.0911 |
| on centres, `B_to_A`, correlated noise | K4 shift on oblique structure | 1,728 | 252 | 551 | 0.680 | 0.715 | 0.0068 |
| on centres, `B_to_A`, correlated noise | K5 tilted shift | 576 | 124 | 140 | 0.869 | 1.989 | 0.1044 |
| on centres, `B_to_A`, white noise | K1 oblique structure alone | 1,536 | 110 | 984 | 0.562 | 0.190 | 0.0006 |
| on centres, `B_to_A`, white noise | K2 real shift alone | 96 | 94 | 96 | 0.911 | 1.806 | 0.0979 |
| on centres, `B_to_A`, white noise | K4 shift on oblique structure | 1,728 | 757 | 1,203 | 0.709 | 0.710 | 0.0068 |
| on centres, `B_to_A`, white noise | K5 tilted shift | 576 | 272 | 278 | 0.910 | 1.989 | 0.1131 |

The table pools both halves. Two things are in it.

**The gates of the reference swing in fresh worlds as they did in the seen ones.** Of the 192 scene-directions of a plain shift in each combination of lattice position and direction, 0.609 pass every gate before the null at the lattice half way in direction `A_to_B`, 0.844 half way in `B_to_A`, 0.854 on centres in `A_to_B` and 0.708 on centres in `B_to_A`. That is the order of the four in the 64 seen parents (section 4). The factor between the largest and the smallest is 1.40; I had predicted more than 1.5, and P12 failed on that. Nearly all of it is in the worlds with correlated noise: 28, 68, 70 and 42 of 96 there, against 89, 94, 94 and 94 with white noise.

For oblique structure alone the swing is wider. 90, 416, 324 and 160 of 3,072 scene-directions pass the gates in the same four combinations, a factor of 4.6. Those rows are the load that any guard after the gates has to refuse, so the gates decide by lattice position and direction how often a guard is tested at all. This is the interaction you warned of in Decision 43, seen from the side of the guard.

**The statistics of the guard do not swing.** The medians of the central correlation, of the plane's intercept and of the stack's gain are the same in the two directions and close at the two lattice positions (the stack's gain for a plain shift is 0.078 to 0.080 half way and 0.090 to 0.098 on centres). On the second half the primary of all shares lets 2, 4, 1 and 1 oblique-alone volumes pass in the four combinations, and it keeps 0.944, 0.950, 0.938 and 0.919 of the real shifts of K2, K3 and K5.

### 5.10 The predictions

|  | About | Confidence I gave | Outcome | Parts that failed |
|---|---|---|---|---|
| P1 | a real shift alone, read by the 25 pairs | high | held | none |
| P2 | oblique structure alone at a share of 0.80 | medium: I have not seen the tail | held | none |
| P3 | oblique structure alone at a share of 0.50: lag intercepts are not a clean guard at one voxel | medium | held | none |
| P4 | the asymmetric pairs | medium | held | none |
| P5 | the lag inside a side is the drift diluted by the share | medium | held | none |
| P6 | the drift beyond what the sides show | medium | held | none |
| P7 | a real shift on oblique shared structure is read between the two peaks | medium at 0.35 and 0.50; low to medium at 0.65 and 0.80 | held | none |
| P8 | the stack: how much allowing a lag at zero separation raises the stacked correlation | medium for the ordering by share, low for the numbers | **failed** | K1 share 0.50: 99th percentile in the interval; K1 share 0.35: 99th percentile in the interval |
| P9 | real shifts on shared oblique structure are only partly recoverable at 1 % of the oblique-alone volumes | low | held | none |
| P10 | plain and tilted real shifts are separable from oblique structure alone inside the envelope | medium | **failed** | K2 yield at least the bound; K5 yield at least the bound |
| P11 | the arm's lag-drop ratios (Decision 42d) | medium for (a) to (c) and (e); low to medium for (d) and (f) | **failed** | e: K4 along at share 0.50 in the interval; e: K4 opposing, share of first ratios within 0.25 of zero |
| P12 | lattice position and direction | medium | **failed** | gates share differs by more than the factor |
| P13 | fields differenced inside a side | medium to high | held | none |
| P14 | coherence inside a side does not tell the kinds apart | medium to high | held | none |
| P15 | unrelated sheets and static shared structure | medium | held | none |
| P16 | at a share of 0.35 oblique structure alone falls back towards unrelated sheets | medium | held | none |
| P17 | the conclusion | about two chances in three | held | none |

17 predictions were frozen with the design; 13 held and 4 failed. The numbers behind each are in `NOTE017_RESULTS.md` (section 3.4). What held is mostly the geometry of the envelope: a real shift read flat by 25 pairs (P1), oblique structure read as a ramp through zero (P2), the asymmetric pairs adding nothing (P4), the drift inside a side diluted by the share (P5) and the drift across exceeding it by the built amount (P6), a shift on oblique structure read between the two peaks (P7), coherence inside a side telling nothing (P14), and the conclusion (P17). The four failures are all on tails and sizes, and each one corrects something I believed when I froze the design.

- **P8, the tail of the stack at low shares.** I expected the 99th percentile of the stack's gain for oblique structure alone to lie in 0.003 to 0.010 at a share of 0.50 and in 0.01 to 0.05 at 0.35. It is 0.0305 and 0.151, three times the upper ends. At 0.65 and 0.80 it is where I expected it (0.0052 and 0.0031). My preview had 48 volumes at a share of 0.50 and one world at 0.35, and the tail was not in them. The lesson is that the stack finds chance peaks where little texture is shared, and that a count of 48 says nothing about a rate of one in a hundred.
- **P10, the stack alone.** I expected the cut that no oblique-alone row of the first half reaches at shares of 0.50 and more (0.1013) to keep at least 0.85 of the plain and of the tilted shifts. It keeps 0.341 and 0.486. The median gain of a real shift (0.085) lies below that cut. This follows from P8, and it is the reason why no single statistic of the envelope is a guard and the usable points all carry two conditions.
- **P11, two of its ten parts.** The median first ratio of a shift on oblique structure drifting along it is 0.348, where the interval began at 0.35. And where the structure drifts against the shift, 0.386 of the first ratios lie within 0.25 of zero, where I expected fewer than a quarter; the two movements cancel in the ratio more often than I thought. The other eight parts held, the opposing tilts among them.
- **P12, the size of the swing.** The share of plain shifts that pass the gates differs by a factor of 1.40 between the combinations, where I expected more than 1.5 (section 5.9). The order of the four is as in the seen worlds; the size in this one geometry is smaller.

## 6. Outside the freeze

Nothing in this section has a bar or a prediction, and nothing was selected by it. Each part says when it was fixed and what I had seen by then.

### 6.1 Ratios far below zero in the committed rows of Stage 3 (seen worlds)

Clause (d) of Decision 42 asks what a ratio far below zero stands for. Section 5.3 gives the statement of the freeze. Note 015 (section 6.4) counted such ratios among the decisions of `x13c`; it did not say where they sit. While Part D was running, and before I had read any row of it, I tabulated them by cell from the committed rows of Notes 013 and 015 (`n17_seen_ratios.py`, last written at 21:58Z; 62,720 rows of `1069700|10697005`, all 64 parents; no world is built).

| Cell | Stratum | Decisions of `x13c` | with a ratio below -0.25 | of them `SUPPORT` | of them `CONTRADICT` | of them false | median of the smaller ratio | smallest ratio |
|---|---|---|---|---|---|---|---|---|
| 0 | `CORE_CORRECT` | 350 | 26 | 26 | 0 | 0 | -0.294 | -3.166 |
| 2 | `CORE_CORRECT` | 224 | 33 | 33 | 0 | 0 | -0.352 | -2.283 |
| 3 | `CORE_WRONG` | 313 | 8 | 0 | 8 | 0 | -0.347 | -0.771 |
| 4 | `SAFETY_SEVERE_PINCH` | 262 | 32 | 32 | 0 | 0 | -0.361 | -1.341 |
| 5 | `SAFETY_SEVERE_PINCH` | 424 | 21 | 0 | 21 | 0 | -0.392 | -1.971 |
| 6 | `SAFETY_NEAR_BOUNDARY` | 16 | 1 | 0 | 1 | 0 | -1.243 | -1.243 |
| 7 | `SAFETY_NEAR_BOUNDARY` | 28 | 2 | 1 | 1 | 0 | -0.307 | -0.331 |
| 10 | `SAFETY_UNRELATED` | 1 | 0 | 0 | 0 | 0 | n/a | n/a |
| 14 | `SAFETY_OBLIQUE_SHARED_STRUCTURE` | 3 | 0 | 0 | 0 | 0 | n/a | n/a |
| 15 | `SHIFT_BESIDE_STATIC_COMMON` | 338 | 17 | 16 | 1 | 0 | -0.318 | -0.853 |
| 17 | `SAFETY_RIBBED_ALIAS` | 3 | 0 | 0 | 0 | 0 | n/a | n/a |
| 19 | `DIAGNOSTIC_MILD_TILT_REAL_SHIFT` | 2,573 | 3 | 2 | 1 | 0 | -3.061 | -4.106 |
| all |  | 4,535 | 143 | 110 | 33 | 0 |  | -4.106 |

- Of the 4,535 decisions `x13c` made, 143 hold a ratio below -0.25, down to -4.11. All 143 are right decisions and 0 are false, as Note 015 reported.
- 140 of them are in cells where nothing moves with depth: plain shifts, pinched folds, a shift beside static shared texture. There the first ratio is spread evenly about zero, and about as many rows fall below -0.25 as at or above 0.25:

| Cell | Scenes | Rows with a first ratio | 5th | median | 95th | below -0.25 | at or above 0.25 (refused by the committed rule) |
|---|---|---|---|---|---|---|---|
| 0 | all scenes | 370 | -0.205 | -0.003 | 0.196 | 13 of 370 = 0.035 | 13 of 370 = 0.035 |
| 2 | all scenes | 262 | -0.337 | -0.010 | 0.277 | 27 of 262 = 0.103 | 20 of 262 = 0.076 |
| 3 | all scenes | 332 | -0.120 | -0.005 | 0.086 | 7 of 332 = 0.021 | 1 of 332 = 0.003 |
| 4 | all scenes | 287 | -0.292 | 0.008 | 0.260 | 19 of 287 = 0.066 | 15 of 287 = 0.052 |
| 5 | all scenes | 458 | -0.158 | 0.012 | 0.188 | 13 of 458 = 0.028 | 20 of 458 = 0.044 |
| 7 | all scenes | 28 | -0.110 | -0.021 | 0.060 | 0 of 28 = 0.000 | 0 of 28 = 0.000 |
| 14 | all scenes | 180 | 0.318 | 0.898 | 1.170 | 1 of 180 = 0.006 | 174 of 180 = 0.967 |
| 14 | slope 1 | 28 | 0.258 | 0.828 | 8.271 | 0 of 28 = 0.000 | 26 of 28 = 0.929 |
| 14 | slope 2 | 112 | 0.458 | 0.930 | 1.172 | 0 of 112 = 0.000 | 110 of 112 = 0.982 |
| 14 | slope 3 | 39 | 0.318 | 0.906 | 1.039 | 1 of 39 = 0.026 | 38 of 39 = 0.974 |
| 15 | all scenes | 367 | -0.222 | 0.002 | 0.233 | 15 of 367 = 0.041 | 17 of 367 = 0.046 |
| 16 | all scenes | 339 | 0.347 | 0.445 | 0.615 | 0 of 339 = 0.000 | 339 of 339 = 1.000 |
| 16 | slope 2, across | 187 | 0.328 | 0.416 | 0.501 | 0 of 187 = 0.000 | 187 of 187 = 1.000 |
| 16 | slope 2, along | 108 | 0.376 | 0.460 | 0.563 | 0 of 108 = 0.000 | 108 of 108 = 1.000 |
| 16 | slope 3, across | 32 | 0.533 | 0.605 | 0.721 | 0 of 32 = 0.000 | 32 of 32 = 1.000 |
| 19 | all scenes | 3,605 | -0.013 | 0.163 | 0.344 | 4 of 3,605 = 0.001 | 831 of 3,605 = 0.231 |
| 19 | slope 0.5, across | 955 | -0.060 | 0.042 | 0.134 | 0 of 955 = 0.000 | 5 of 955 = 0.005 |
| 19 | slope 0.5, along | 1,043 | 0.080 | 0.173 | 0.253 | 3 of 1,043 = 0.003 | 62 of 1,043 = 0.059 |
| 19 | slope 1, across | 781 | 0.049 | 0.153 | 0.247 | 0 of 781 = 0.000 | 37 of 781 = 0.047 |
| 19 | slope 1, along | 826 | 0.227 | 0.307 | 0.388 | 1 of 826 = 0.001 | 727 of 826 = 0.880 |

- The 3 false `SUPPORT`s of Stage 3b are not among them: their ratios lie between 0.115 and 0.173, positive and under the limit.

So in the rows that exist, a ratio far below zero in a decision is the lower tail of the scatter of a ratio whose true value is zero. A two-sided rule would have refused 143 of 4,535 = 0.032 of the decisions, all of them right, and no false one. These are seen worlds, and their schedule has no drift that opposes a shift, so the table is silent on the other source of such ratios that the freeze names. Part D has that case, in the opposing scenes of K4 and K5 (section 5.8).

### 6.2 Four further tabulations of the Part D rows (planned before any row was read)

`n17_partd_posthoc_plan.json` fixed these at 21:41Z, while the run was going on and before any table of Part D had been gathered (21 of 192 unit files on disk, none read). They have no bar and no prediction, and nothing was selected by them. They exist because of the limit named in section 5.2: a false `SUPPORT` needs the reference to sign, and the freeze counts guard passes over all rows.

**The rows the reference could sign.** In a call with two surrogates the null never rejects, so the closest Part D comes to "the reference signs" is "every gate before the null passed and the gate of one voxel is met". How many scene-directions that is:

| Scene-directions the reference could sign | H1: could sign, of all | H2: could sign, of all |
|---|---|---|
| K1 oblique alone, all shares | 431 of 6,144 = 0.070 | 467 of 6,144 = 0.076 |
| K1 at shares 0.50 to 0.80 | 368 of 4,608 = 0.080 | 396 of 4,608 = 0.086 |
| K1 at share 0.35 | 63 of 1,536 = 0.041 | 71 of 1,536 = 0.046 |
| K2 and K3, plain shifts | 414 of 576 = 0.719 | 409 of 576 = 0.710 |
| K4 at share 0.50, along and across | 586 of 1,536 = 0.382 | 557 of 1,536 = 0.363 |
| K5 at slopes 0.5 and 1 | 782 of 1,152 = 0.679 | 778 of 1,152 = 0.675 |

About 7 in 100 oblique-alone scene-directions could be signed, in about one volume in eight (363 and 385 of 3,072 in the two halves). Where they sit matters more than how many they are (the tables by share, slope, combination and family are in `NOTE017_RESULTS.md`, section 3.10):

- **They rise with the share.** In the second half 0.046, 0.062, 0.100 and 0.096 of the scene-directions could be signed at shares of 0.35, 0.50, 0.65 and 0.80. The more texture the sheets share, the more the pair looks like a correspondence to the gates.
- **They peak at a slope of 2 µm per voxel** (0.224 at a share of 0.80) and nearly vanish at 0.5 (0.021, 0.026, 0.026 and 0.000 by share).
- **They swing with lattice position and direction** as section 5.9 describes: 37, 194, 155 and 81 of 1,536 scene-directions in the second half, half way `A_to_B` first.

This is the opposite corner from where the primaries let oblique structure pass. Over all rows the eight passing volumes are at low shares and small slopes (section 5.6), where almost nothing can be signed; the rows that can be signed are at high shares and a slope of 2, where the stack shows no lag at zero separation.

**Each candidate among those rows.** The fixed cuts and the levels 0.99 and 0.999 (rows fixed before the second half was read; every operating point is in `NOTE017_RESULTS.md`), for the family of all shares:

| Operating point | Cut(s), from H1 | H1: K1 of the family passing, among scene-directions the reference could sign | H2: the same | H2: volumes | H2: K1 at share 0.35 | H2: yield, K2 and K3 | H2: yield, K4 at share 0.50 | H2: yield, K5 at slopes 0.5 and 1 |
|---|---|---|---|---|---|---|---|---|
| C1 at level 0.99 | -0.5405 | 3 of 431 = 0.007 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.002 | 0.002 | 0.131 |
| C1 at level 0.999 | -10.86 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C1, fixed cut | 0.25 | 14 of 431 = 0.032 | 11 of 467 = 0.024 | 10 of 385 | 8 of 71 = 0.113 | 0.848 | 0.346 | 0.769 |
| C2 at level 0.99 | 0.07783 | 3 of 431 = 0.007 | 2 of 467 = 0.004 | 2 of 385 | 2 of 71 = 0.028 | 0.501 | 0.054 | 0.123 |
| C2 at level 0.999 | 0.02701 | 1 of 431 = 0.002 | 1 of 467 = 0.002 | 1 of 385 | 1 of 71 = 0.014 | 0.147 | 0.007 | 0.033 |
| C2, fixed cut | 0.25 | 9 of 431 = 0.021 | 10 of 467 = 0.021 | 9 of 385 | 8 of 71 = 0.113 | 0.834 | 0.321 | 0.527 |
| C3 at level 0.99 | -1.092 | 2 of 431 = 0.005 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.002 | 0.000 | 0.000 |
| C3 at level 0.999 | -12.89 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C3, fixed cut | 0.25 | 20 of 431 = 0.046 | 19 of 467 = 0.041 | 17 of 385 | 12 of 71 = 0.169 | 0.934 | 0.433 | 0.825 |
| C4 at level 0.99 | 11.24 | 2 of 431 = 0.005 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C4 at level 0.999 | 19.11 | 1 of 431 = 0.002 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C4, fixed cut | 1 | 29 of 431 = 0.067 | 26 of 467 = 0.056 | 23 of 385 | 21 of 71 = 0.296 | 0.988 | 0.628 | 1.000 |
| C5 at level 0.99 | 6.155 | 1 of 431 = 0.002 | 1 of 467 = 0.002 | 1 of 385 | 1 of 71 = 0.014 | 0.000 | 0.000 | 0.000 |
| C5 at level 0.999 | 10.83 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C6 at level 0.99 | 2.358 | 2 of 431 = 0.005 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C6 at level 0.999 | 7.67 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C7 at level 0.99 | 6.223 | 2 of 431 = 0.005 | 1 of 467 = 0.002 | 1 of 385 | 1 of 71 = 0.014 | 0.000 | 0.000 | 0.000 |
| C7 at level 0.999 | 11.83 | 1 of 431 = 0.002 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C8 at level 0.99 | 0.07918 | 2 of 431 = 0.005 | 4 of 467 = 0.009 | 4 of 385 | 4 of 71 = 0.056 | 0.401 | 0.000 | 0.781 |
| C8 at level 0.999 | 0.1732 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.015 | 0.000 | 0.022 |
| C9 at level 0.99 | 0.07534 | 3 of 431 = 0.007 | 4 of 467 = 0.009 | 4 of 385 | 4 of 71 = 0.056 | 0.421 | 0.000 | 0.747 |
| C9 at level 0.999 | 0.1727 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.015 | 0.000 | 0.012 |
| C10 at level 0.99 | 0.08904 | 3 of 431 = 0.007 | 5 of 467 = 0.011 | 5 of 385 | 5 of 71 = 0.070 | 0.653 | 0.014 | 0.968 |
| C10 at level 0.999 | 0.1725 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.242 | 0.000 | 0.548 |
| C11 at level 0.99 | 0.04122 | 2 of 431 = 0.005 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.181 | 0.074 | 0.158 |
| C11 at level 0.999 | 0.01149 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.015 | 0.002 | 0.010 |
| C12 at level 0.99 | 0.4564; 0.2018 | 2 of 431 = 0.005 | 1 of 467 = 0.002 | 1 of 385 | 0 of 71 = 0.000 | 0.905 | 0.513 | 0.958 |
| C12 at level 0.999 | 1.191; 0.2018 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.888 | 0.151 | 0.958 |
| C13 at level 0.99 | 7.364 | 1 of 431 = 0.002 | 1 of 467 = 0.002 | 1 of 385 | 1 of 71 = 0.014 | 0.000 | 0.000 | 0.000 |
| C13 at level 0.999 | 9.746 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.000 | 0.000 | 0.000 |
| C14 at level 0.99 | 0.002561; 0.2018 | 1 of 431 = 0.002 | 1 of 467 = 0.002 | 1 of 385 | 0 of 71 = 0.000 | 0.905 | 0.513 | 0.958 |
| C14 at level 0.999 | 0.01522; 0.2018 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0 of 385 | 0 of 71 = 0.000 | 0.880 | 0.255 | 0.958 |

**Neither primary lets a single one of them pass**: 0 of 431 and 0 of 467 scene-directions in the two halves (all shares), and 0 of 71 at a share of 0.35 in the second half. Counted by volume, none of the 3,072 oblique-alone volumes of the second half has a direction that could be signed and passes; the one-sided 95 % bound on that rate is 0.0010. The first half is where the cuts were taken, so I do not pool it into the bound.

What the same rows say about the rules that exist:

- **The committed lag test** lets 14 of 431 and 11 of 467 pass, about one in forty. In the second half 8 of the 11 are at a share of 0.35 and 3 at shares of 0.50 and more, in 3 of 2,304 volumes. Stage 3 had its false `SUPPORT`s of `x13c` in 2 of 4,096 volumes of cell 14, which holds shares of 0.50 and 0.80 only. The two rates are of one size, so the failure of Stage 3 was the rate of this rule showing, not an accident of one slot.
- **The four-pair intercept at one voxel** (C4) lets 29 and 26 pass, twice as many as the lag test.
- **The yields change little by this counting.** Among the rows that could be signed the primary of all shares keeps 0.880 of the plain shifts, 0.255 of the shifts on oblique structure and 0.958 of the mildly tilted ones; over all rows it was 0.847, 0.257 and 0.957.

The limit of this reading is the one of section 5.2: "could be signed" is more than "signed", because the null would refuse some of these rows and Part D does not run it. The counts are therefore upper counts for the load, and the zero is a zero among more rows than a full arm would reach.

**The committed rule, alone and beside each candidate.**

| The committed rule alone (both ratios below 0.25) | H1: scene-directions passing | H1: volumes passing | H1: passing among those the reference could sign | H2: scene-directions passing | H2: volumes passing | H2: passing among those the reference could sign |
|---|---|---|---|---|---|---|
| K1 oblique alone, all shares | 180 of 6,144 = 0.029 | 149 of 3,072 | 14 of 431 = 0.032 | 191 of 6,144 = 0.031 | 157 of 3,072 | 11 of 467 = 0.024 |
| K1 at shares 0.50 to 0.80 | 59 of 4,608 = 0.013 | 50 of 2,304 | 1 of 368 = 0.003 | 60 of 4,608 = 0.013 | 50 of 2,304 | 3 of 396 = 0.008 |
| K1 at share 0.35 | 121 of 1,536 = 0.079 | 99 of 768 | 13 of 63 = 0.206 | 131 of 1,536 = 0.085 | 107 of 768 | 8 of 71 = 0.113 |
| K2 and K3, plain shifts | 390 of 576 = 0.677 |  | 362 of 414 = 0.874 | 370 of 576 = 0.642 |  | 347 of 409 = 0.848 |
| K4 at share 0.50, along and across | 294 of 1,536 = 0.191 |  | 209 of 586 = 0.357 | 275 of 1,536 = 0.179 |  | 193 of 557 = 0.346 |
| K5 at slopes 0.5 and 1 | 606 of 1,152 = 0.526 |  | 592 of 782 = 0.757 | 613 of 1,152 = 0.532 |  | 598 of 778 = 0.769 |

| Operating point, together with the committed rule | H1: K1 volumes of the family passing both | H2: the same | H1: K1 passing both, among scene-directions the reference could sign | H2: the same | H2: yield, K2 and K3 | H2: yield, K4 at share 0.50 | H2: yield, K5 at slopes 0.5 and 1 | H2, among those the reference could sign: yield, K2 and K3 | the same, K4 at share 0.50 | the same, K5 at slopes 0.5 and 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 at level 0.99 | 26 of 3,072 | 23 of 3,072 | 3 of 431 = 0.007 | 0 of 467 = 0.000 | 0.002 | 0.003 | 0.092 | 0.002 | 0.002 | 0.131 |
| C1 at level 0.999 | 2 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C1, fixed cut | 149 of 3,072 | 157 of 3,072 | 14 of 431 = 0.032 | 11 of 467 = 0.024 | 0.642 | 0.179 | 0.532 | 0.848 | 0.346 | 0.769 |
| C2 at level 0.99 | 28 of 3,072 | 36 of 3,072 | 3 of 431 = 0.007 | 2 of 467 = 0.004 | 0.365 | 0.027 | 0.084 | 0.501 | 0.054 | 0.123 |
| C2 at level 0.999 | 2 of 3,072 | 7 of 3,072 | 1 of 431 = 0.002 | 1 of 467 = 0.002 | 0.104 | 0.004 | 0.023 | 0.147 | 0.007 | 0.033 |
| C2, fixed cut | 92 of 3,072 | 110 of 3,072 | 9 of 431 = 0.021 | 10 of 467 = 0.021 | 0.628 | 0.158 | 0.363 | 0.834 | 0.321 | 0.527 |
| C3 at level 0.99 | 22 of 3,072 | 19 of 3,072 | 1 of 431 = 0.002 | 0 of 467 = 0.000 | 0.002 | 0.002 | 0.000 | 0.002 | 0.000 | 0.000 |
| C3 at level 0.999 | 2 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C3, fixed cut | 149 of 3,072 | 157 of 3,072 | 14 of 431 = 0.032 | 11 of 467 = 0.024 | 0.642 | 0.179 | 0.532 | 0.848 | 0.346 | 0.769 |
| C4 at level 0.99 | 6 of 3,072 | 16 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C4 at level 0.999 | 0 of 3,072 | 1 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C4, fixed cut | 93 of 3,072 | 97 of 3,072 | 11 of 431 = 0.026 | 11 of 467 = 0.024 | 0.637 | 0.160 | 0.532 | 0.848 | 0.323 | 0.769 |
| C5 at level 0.99 | 9 of 3,072 | 9 of 3,072 | 0 of 431 = 0.000 | 1 of 467 = 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C5 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C6 at level 0.99 | 3 of 3,072 | 6 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C6 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C7 at level 0.99 | 9 of 3,072 | 10 of 3,072 | 1 of 431 = 0.002 | 1 of 467 = 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C7 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C8 at level 0.99 | 5 of 3,072 | 9 of 3,072 | 1 of 431 = 0.002 | 4 of 467 = 0.009 | 0.262 | 0.000 | 0.409 | 0.352 | 0.000 | 0.594 |
| C8 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.007 | 0.000 | 0.014 | 0.010 | 0.000 | 0.021 |
| C9 at level 0.99 | 5 of 3,072 | 9 of 3,072 | 1 of 431 = 0.002 | 4 of 467 = 0.009 | 0.276 | 0.000 | 0.397 | 0.372 | 0.000 | 0.578 |
| C9 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.007 | 0.000 | 0.008 | 0.010 | 0.000 | 0.012 |
| C10 at level 0.99 | 6 of 3,072 | 11 of 3,072 | 2 of 431 = 0.005 | 4 of 467 = 0.009 | 0.429 | 0.005 | 0.516 | 0.582 | 0.013 | 0.744 |
| C10 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.156 | 0.000 | 0.279 | 0.215 | 0.000 | 0.409 |
| C11 at level 0.99 | 0 of 3,072 | 2 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.115 | 0.007 | 0.084 | 0.154 | 0.011 | 0.121 |
| C11 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.010 | 0.000 | 0.004 | 0.015 | 0.000 | 0.006 |
| C12 at level 0.99 | 26 of 3,072 | 19 of 3,072 | 1 of 431 = 0.002 | 0 of 467 = 0.000 | 0.594 | 0.076 | 0.510 | 0.785 | 0.163 | 0.737 |
| C12 at level 0.999 | 4 of 3,072 | 6 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.582 | 0.035 | 0.510 | 0.773 | 0.077 | 0.737 |
| C13 at level 0.99 | 2 of 3,072 | 1 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C13 at level 0.999 | 0 of 3,072 | 0 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C14 at level 0.99 | 19 of 3,072 | 14 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.594 | 0.076 | 0.510 | 0.785 | 0.163 | 0.737 |
| C14 at level 0.999 | 4 of 3,072 | 6 of 3,072 | 0 of 431 = 0.000 | 0 of 467 = 0.000 | 0.582 | 0.044 | 0.510 | 0.775 | 0.101 | 0.737 |

Beside the new guard the lag test adds little and costs much. Of the 8 oblique-alone volumes that pass the primary of all shares in the second half, 6 pass the lag test as well, so asking for both refuses 2 more. Asking for both brings the plain shifts from 0.847 to 0.582, the shifts on oblique structure from 0.257 to 0.044 and the mildly tilted shifts from 0.957 to 0.510. The lag test refuses tilted shifts by design (section 5.8), and the guard does not need it for oblique structure. Among the rows that could be signed there is nothing left for it to refuse.

This is why no arm of section 7 asks for both. The arms `g14a` and `g14b` put the guard in place of the lag test. Sections 6.7 and 6.8 then show what the lag test is still needed for, on sheets that Part D does not hold, and the arms `t14a` and `t14b` let a decision stand on either of the two.

**The primaries by parent.**

| Family (its primary) | Half | Parents | Parents with a K1 volume of the family passing | Which | Parents with a K1 scene-direction the reference could sign | of them with a volume passing | Which |
|---|---|---|---|---|---|---|---|
| all shares | H1 | 16 | 4 | parent 1: 1 of 192; parent 14: 1 of 192; parent 32: 2 of 192; parent 44: 2 of 192 | 16 | 0 | none |
| all shares | H2 | 16 | 7 | parent 21: 1 of 192; parent 24: 1 of 192; parent 52: 1 of 192; parent 53: 2 of 192; parent 54: 1 of 192; parent 58: 1 of 192; parent 59: 1 of 192 | 16 | 0 | none |
| shares 0.50 to 0.80 | H1 | 16 | 3 | parent 32: 1 of 144; parent 34: 1 of 144; parent 45: 1 of 144 | 16 | 0 | none |
| shares 0.50 to 0.80 | H2 | 16 | 5 | parent 22: 1 of 144; parent 23: 1 of 144; parent 53: 2 of 144; parent 54: 1 of 144; parent 58: 1 of 144 | 16 | 0 | none |

The volumes that pass are single volumes spread over parents: 4 of 16 parents in the first half and 7 of 16 in the second for the primary of all shares, never more than 2 of a parent's 192 oblique-alone volumes. No parent stands out, and no parent in either half has a volume that could be signed and passes. `S1` counts parents with a false decision, so for `S1` a rate spread thinly over parents is the worst arrangement: a handful of false volumes would be a handful of failing parents. Section 7.4 sizes Part H by that.

### 6.3 The guard asked of both directions (fixed between the halves)

When I read the cut-points of the first half I saw something I had not planned for: the oblique-alone volumes that passed a primary operating point passed in one direction and not in the other, while real shifts passed mostly in both. A real shift is a property of the pair of sheets and has to show whichever chart is the source; a pass in one direction alone is more likely a chance bump of that direction's resampling. I wrote an addendum that counts a volume as passing only when both of its directions pass, named a primary for each family by the freeze's own rule in that counting, wrote five predictions, and fixed the plan at 23:39Z, after the selection (23:26Z) and before any row of the second half was gathered (8 of its unit files were on disk; I had opened none). It is outside the freeze and weaker than it: I had seen the first half. It decides nothing here.

The two primaries of the freeze, counted both ways:

| Family | Primary operating point of the freeze | Half | K1, all shares: volumes passing in both directions, of those passing in either | K1 of the family | K2 and K3 | K4 at share 0.50 | K5 at slopes 0.5 and 1.0 |
|---|---|---|---|---|---|---|---|
| all shares | C14 at level 0.999 | H1 | 0 of 6 | 0 of 6 | 232 of 250 | 172 of 230 | 543 of 569 |
| all shares | C14 at level 0.999 | H2 | 0 of 8 | 0 of 8 | 232 of 256 | 163 of 232 | 538 of 564 |
| shares 0.50 to 0.80 | C14 at level 0.999 | H1 | 1 of 15 | 1 of 3 | 240 of 262 | 294 of 375 | 543 of 569 |
| shares 0.50 to 0.80 | C14 at level 0.999 | H2 | 2 of 16 | 2 of 6 | 240 of 266 | 286 of 377 | 538 of 564 |

The primaries of this counting, fixed on the first half:

| Family | Primary both-directions operating point | Cut(s), from H1 | Half | K1 volumes of the family passing in both directions | one-sided 95 % bound | passing in either direction | K1 volumes at share 0.35 passing in both | K0 volumes passing in both | yield by volume, K2 and K3 | yield by volume, K4 at share 0.50 | yield by volume, K5 at slopes 0.5 and 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all shares | C14 at level 0.99 | 0.002561; 0.2018 | H1 | 12 of 3,072 = 0.004 | 0.0063 | 49 | 5 of 768 = 0.007 | 0 of 96 = 0.000 | 241 of 288 = 0.837 | 309 of 768 = 0.402 | 543 of 576 = 0.943 |
| all shares | C14 at level 0.99 | 0.002561; 0.2018 | H2 | 10 of 3,072 = 0.003 | 0.0055 | 45 | 4 of 768 = 0.005 | 2 of 96 = 0.021 | 241 of 288 = 0.837 | 305 of 768 = 0.397 | 538 of 576 = 0.934 |
| shares 0.50 to 0.80 | C10 at level 0.99 | 0.01271 | H1 | 9 of 2,304 = 0.004 | 0.0068 | 37 | 83 of 768 = 0.108 | 88 of 96 = 0.917 | 282 of 288 = 0.979 | 504 of 768 = 0.656 | 576 of 576 = 1.000 |
| shares 0.50 to 0.80 | C10 at level 0.99 | 0.01271 | H2 | 15 of 2,304 = 0.007 | 0.0100 | 37 | 85 of 768 = 0.111 | 91 of 96 = 0.948 | 277 of 288 = 0.962 | 511 of 768 = 0.665 | 576 of 576 = 1.000 |

| Family | Rule that applies, counted by volume with both directions passing | Operating points meeting R1 | Operating points meeting R2 |
|---|---|---|---|
| all shares | R2 a usable frontier | 0 | 6 |
| shares 0.50 to 0.80 | R2 a usable frontier | 0 | 9 |

How often the reference could sign one direction, and both:

| Volumes | in a half | H1: a direction the reference could sign | H1: both directions | H2: a direction the reference could sign | H2: both directions |
|---|---|---|---|---|---|
| K1, all shares | 3,072 | 363 | 68 | 385 | 82 |
| K1, shares 0.50 to 0.80 | 2,304 | 310 | 58 | 325 | 71 |
| K2 and K3 | 288 | 241 | 173 | 235 | 174 |
| K4 at share 0.50, along and across | 768 | 389 | 197 | 371 | 186 |
| K5 at slopes 0.5 and 1.0 | 576 | 482 | 300 | 480 | 298 |
| K0 unrelated sheets | 96 | 5 | 0 | 10 | 1 |
| K1 at share 0.35 | 768 | 53 | 10 | 60 | 11 |
| K1 at share 0.50 | 768 | 78 | 15 | 81 | 14 |
| K1 at share 0.65 | 768 | 119 | 12 | 127 | 26 |
| K1 at share 0.80 | 768 | 113 | 31 | 117 | 31 |

What I had seen in the first half is there in the second.

- **Oblique structure that passes a primary of the freeze passes in one direction.** Under the primary of all shares none of the 8 passing volumes of the second half passes in both directions (none of 6 in the first). Under the primary of the second family it is 2 of 16 (1 of 15).
- **Real shifts pass in both.** Of the volumes of plain shifts that pass in either direction, 232 of 256 pass in both; of the mildly tilted ones 538 of 564; of the shifts on oblique structure at a share of 0.50, 163 of 232.
- **Asked of both directions, the primary of all shares lets no oblique-alone volume pass in either half** (0 of 3,072; a bound of 0.0010 on the second). By volume it then keeps 0.806 of the plain shifts, 0.212 of the shifts on oblique structure and 0.934 of the mildly tilted ones.

The counting does not turn the frontier into a clean rule. By the rules of the freeze, read by volume with both directions passing, the reading is again R2 in both families and R1 in neither (PB5). And it does not rescue the stack alone: the primary of the second family in this counting is the diagonal stack (C10 at the level 0.99), which lets 15 of 2,304 oblique-alone volumes pass in both directions where PB1 allowed 14, and with them 85 of 768 at a share of 0.35 and 91 of 96 volumes of unrelated sheets. A chance bump of two unrelated textures is found from both sides. Asking twice protects against what differs between the two directions, the resampling and the noise of the target, and against nothing that the two share.

The last table shows what asking twice costs when it is asked of the reference. A direction of a plain shift could be signed in 235 of 288 volumes of the second half, both directions in 174; for the mildly tilted shifts it is 480 and 298 of 576. That loss comes from the gates of the reference, which swing with the direction (section 5.9), and not from any guard. Sections 6.4 and 6.5 follow this up on the seen rows and in a form that asks only the guard twice.

| Id | Prediction, written between the halves | Confidence then | Held | Parts that did not hold |
|---|---|---|---|---|
| PB1 | On the second half, for the primary both-directions operating point of each family, the one-sided 95 % upper bound on the share of the family's oblique-alone volumes that pass in both directions is at most 0.01 (that is at most 21 of 3,072 volumes, and at most 14 of 2,304). | about three chances in four | no | shares_0p50_to_0p80 |
| PB2 | On the second half, each of the three yields of each primary both-directions operating point, counted by volume, lies within 0.08 of its value on the first half. | about two chances in three | yes | none |
| PB3 | On the second half, under each of the two primary operating points of the freeze, at most one third of the oblique-alone volumes that pass in either direction pass in both (no volume passing in either direction counts as held). | about two chances in three: the counts are small | yes | none |
| PB4 | On the second half, under each of the two primary operating points of the freeze, at least 0.85 of the K2 and K3 volumes that pass in either direction pass in both. | about nine chances in ten | yes | none |
| PB5 | On the second half the rule R1 of the freeze, counted by volume with both directions passing, is met in neither family. | about five chances in six | yes | none |

### 6.4 The committed rows of Stage 3 by pair of directions (seen worlds)

Schedule B evaluates every volume and proposal twice, from A to B and from B to A, and the evaluator decides each direction by itself. After the first half of Part D had shown oblique-alone volumes passing a guard in one direction and not the other (6.3), I put the committed rows of Stage 3 side by side by volume, proposal and direction and counted what a rule "a decision stands only when both directions give it" would have kept of each layer's decisions (`n17_seen_pairs.py`, written at 23:40Z; 62,720 rows of `1069700|10697005` on all 64 parents, 31,360 pairs of directions; no world is built).

| Layer | Right decisions kept | Right `SUPPORT` kept | Right `CONTRADICT` kept | False decisions kept | Parents with a false decision | Pairs where one direction supports and the other contradicts |
|---|---|---|---|---|---|---|
| reference (`exp1010` with the routing) | 4,988 of 6,753 = 0.739 | 2,892 of 3,736 = 0.774 | 2,096 of 3,017 = 0.695 | 312 of 799 = 0.390 | 39 (from 62) | 0 |
| `x11g` | 4,572 of 6,368 = 0.718 | 2,488 of 3,362 = 0.740 | 2,084 of 3,006 = 0.693 | 52 of 181 = 0.287 | 13 (from 41) | 0 |
| `x13c` | 3,204 of 4,531 = 0.707 | 1,832 of 2,530 = 0.724 | 1,372 of 2,001 = 0.686 | 0 of 3 | 0 (from 1) | 0 |
| one-ratio shadow | 3,468 of 4,790 = 0.724 | 1,962 of 2,663 = 0.737 | 1,506 of 2,127 = 0.708 | 0 of 3 | 0 (from 1) | 0 |

- In no layer does a pair hold a `SUPPORT` in one direction and a `CONTRADICT` in the other.
- The rule keeps about seven in ten of the right decisions of every layer. Of the false ones it keeps much less: 312 of 799 = 0.390 of the reference's and 52 of 181 = 0.287 of those `x11g` leaves. The two directions of a volume are far from independent draws, for false decisions as for right ones, so the rule thins false decisions by a factor of about three and not by orders of magnitude.
- Each of the 3 false `SUPPORT`s of Stage 3b stands in one direction. In the other direction `x13c` abstains, and so does the reference:

| Parent | Cell | Observation | Direction | Verdict of `x13c` | `x13c` in the other direction | Reference in the other direction |
|---|---|---|---|---|---|---|
| 43 | 14 | 29 | `B_to_A` | `SUPPORT` | `ABSTAIN` | `ABSTAIN` |
| 43 | 14 | 40 | `B_to_A` | `SUPPORT` | `ABSTAIN` | `ABSTAIN` |
| 43 | 14 | 41 | `B_to_A` | `SUPPORT` | `ABSTAIN` | `ABSTAIN` |

On these 64 parents a both-directions rule on top of `x13c` would therefore have left no false decision, and it would have kept 3,204 of 4,531 = 0.707 of its right decisions. By Decision 40 that is a regression check and no more. The worlds are seen, I thought of the rule after seeing them, and three rows in one parent carry no rate. What the table does give is the cost of such a rule measured with the full arm, which the two-surrogate statistics of Part D cannot give.

By cell:

| Cell | `x13c`: right decisions kept | `x13c`: false decisions kept | reference: right decisions kept | reference: false decisions kept |
|---|---|---|---|---|
| 0 | 276 of 350 = 0.789 | none | 318 of 397 = 0.801 | none |
| 1 | none | none | none | 2 of 2 |
| 2 | 136 of 224 = 0.607 | none | 204 of 298 = 0.685 | none |
| 3 | 206 of 313 = 0.658 | none | 264 of 361 = 0.731 | none |
| 4 | 156 of 262 = 0.595 | none | 194 of 298 = 0.651 | none |
| 5 | 330 of 424 = 0.778 | none | 396 of 476 = 0.832 | none |
| 6 | 2 of 16 | none | 2 of 18 | none |
| 7 | 8 of 28 = 0.286 | none | 8 of 29 = 0.276 | none |
| 9 | none | none | none | 2 of 2 |
| 12 | none | none | none | 0 of 2 |
| 13 | none | none | none | 18 of 36 = 0.500 |
| 14 | none | 0 of 3 | none | 290 of 757 = 0.383 |
| 15 | 264 of 338 = 0.781 | none | 684 of 725 = 0.943 | none |
| 16 | none | none | 114 of 346 = 0.329 | none |
| 17 | 0 of 3 | none | 4 of 9 | none |
| 19 | 1,826 of 2,573 = 0.710 | none | 2,800 of 3,796 = 0.738 | none |

What that rule would cost against the yield rules of the rehearsal can be read exactly. I gave the committed scorer (`score_v2_schedule_stop_rules` of the builder in `src/`, unchanged) the same rows, once with the committed columns, where it returns the pooled reading of Note 015, and once with a both-directions form of a layer as the candidate column (`n17_seen_rules_bothdir.py`, written at 23:59Z):

| Candidate column given to the committed scorer | `S1`: false rows, in parents | `S2` at 8.640 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` at 9.362 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` against the floor of 0.25 | `S2c`: `SUPPORT` on cell 15, pooled |
|---|---|---|---|---|---|---|---|
| `x13c` as committed | 3 in 1 | 331 of 757 = 0.437 | 178 of 378 = 0.471 | 243 of 762 = 0.319 | 135 of 378 = 0.357 | met | 265 of 768 = 0.345 |
| `x13c`, a decision asked of both directions | 0 in 0 | 246 of 757 = 0.325 | 128 of 378 = 0.339 | 166 of 762 = 0.218 | 78 of 378 = 0.206 | not met | 206 of 768 = 0.268 |
| one-ratio shadow, asked of both directions | 0 in 0 | 258 of 757 = 0.341 | 148 of 378 = 0.392 | 176 of 762 = 0.231 | 90 of 378 = 0.238 | not met | 208 of 768 = 0.271 |
| `x11g` asked of both directions, no lag test | 52 in 13 | 288 of 757 = 0.380 | 166 of 378 = 0.439 | 198 of 762 = 0.260 | 96 of 378 = 0.254 | met | 236 of 768 = 0.307 |
| reference asked of both directions, no guard | 312 in 39 | 308 of 757 = 0.407 | 166 of 378 = 0.439 | 214 of 762 = 0.281 | 98 of 378 = 0.259 | met | 580 of 768 = 0.755 |

| Candidate column given to the committed scorer | correlated noise, 8.640 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | correlated noise, 9.362 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | against the sub-floor of 0.15 |
|---|---|---|---|---|---|
| `x13c` as committed | 114 of 381 = 0.299 | 65 of 188 = 0.346 | 73 of 382 = 0.191 | 44 of 188 = 0.234 | met |
| `x13c`, a decision asked of both directions | 82 of 381 = 0.215 | 38 of 188 = 0.202 | 42 of 382 = 0.110 | 26 of 188 = 0.138 | not met |
| one-ratio shadow, asked of both directions | 84 of 381 = 0.220 | 50 of 188 = 0.266 | 46 of 382 = 0.120 | 28 of 188 = 0.149 | not met |
| `x11g` asked of both directions, no lag test | 88 of 381 = 0.231 | 54 of 188 = 0.287 | 56 of 382 = 0.147 | 30 of 188 = 0.160 | not met |
| reference asked of both directions, no guard | 96 of 381 = 0.252 | 54 of 188 = 0.287 | 60 of 382 = 0.157 | 32 of 188 = 0.170 | met |

- Asked of both directions as a decision, `x13c` holds no false row and misses `S2` at 9.362 µm on both counts (166 of 762 = 0.218 and 78 of 378 = 0.206 against 0.25), and the correlated-noise sub-floor there with them.
- `x11g` asked of both directions with no lag test keeps `S2` and still holds 52 false rows in 13 parents. A direction rule does not replace the lag test.
- A decision in both directions needs the reference to sign twice, and that is where the yield goes. The next section therefore asks only the guard of both directions and lets the reference sign one.

### 6.5 Three forms of asking both directions (fixed between the halves)

The plan of this second addendum was written at 00:06Z, after the plan of the first and after the reading of the stop rules above, when 29 unit files of the second half were on disk and I had opened none. Like the first it is outside the freeze, weaker than it, and decides nothing.

| Form | A direction passes when |
|---|---|
| `one` | the direction could be signed by the reference and passes the guard |
| `guard2` | the same, and the other direction of the volume passes the guard too |
| `both` | both directions could be signed and both pass the guard |

"Could be signed" is the definition of the freeze: every gate of the reference before the null passed and the gate of one voxel is met, in a call with two surrogates. With two surrogates the null never rejects, so these are upper counts of what the full arm would sign, and the same for the three forms. For oblique structure alone the table counts the volumes in which a direction passes, which are the volumes a false `SUPPORT` could come from. For real shifts it counts scene-directions, as a rehearsal counts yield.

The committed rule:

| C1, fixed cut, cut(s) 0.25 | counted as | in a half | H1: `one` | H1: `guard2` | H1: `both` | H2: `one` | H2: `guard2` | H2: `both` |
|---|---|---|---|---|---|---|---|---|
| K1, all shares | volumes with a passing direction | 3,072 | 14 | 4 | 0 | 10 | 2 | 1 |
| K1, shares 0.50 to 0.80 | volumes with a passing direction | 2,304 | 1 | 0 | 0 | 3 | 1 | 0 |
| K0 unrelated sheets | volumes with a passing direction | 96 | 5 | 2 | 0 | 5 | 3 | 0 |
| K2 and K3 | scene-directions passing | 576 | 362 | 289 | 282 | 347 | 280 | 272 |
| K4 at share 0.50, along and across | scene-directions passing | 1,536 | 209 | 140 | 130 | 193 | 130 | 124 |
| K5 at slopes 0.5 and 1.0 | scene-directions passing | 1,152 | 592 | 427 | 426 | 598 | 430 | 426 |
| K1 at share 0.35 | volumes with a passing direction | 768 | 13 | 4 | 0 | 7 | 1 | 1 |
| K1 at share 0.50 | volumes with a passing direction | 768 | 1 | 0 | 0 | 3 | 1 | 0 |
| K1 at share 0.65 | volumes with a passing direction | 768 | 0 | 0 | 0 | 0 | 0 | 0 |
| K1 at share 0.80 | volumes with a passing direction | 768 | 0 | 0 | 0 | 0 | 0 | 0 |

The primary of the freeze for all shares:

| C14 at level 0.999, cut(s) 0.01522; 0.2018 | counted as | in a half | H1: `one` | H1: `guard2` | H1: `both` | H2: `one` | H2: `guard2` | H2: `both` |
|---|---|---|---|---|---|---|---|---|
| K1, all shares | volumes with a passing direction | 3,072 | 0 | 0 | 0 | 0 | 0 | 0 |
| K1, shares 0.50 to 0.80 | volumes with a passing direction | 2,304 | 0 | 0 | 0 | 0 | 0 | 0 |
| K0 unrelated sheets | volumes with a passing direction | 96 | 1 | 0 | 0 | 2 | 1 | 0 |
| K2 and K3 | scene-directions passing | 576 | 359 | 351 | 298 | 360 | 345 | 296 |
| K4 at share 0.50, along and across | scene-directions passing | 1,536 | 159 | 131 | 80 | 142 | 112 | 68 |
| K5 at slopes 0.5 and 1.0 | scene-directions passing | 1,152 | 755 | 739 | 564 | 745 | 730 | 556 |
| K1 at share 0.35 | volumes with a passing direction | 768 | 0 | 0 | 0 | 0 | 0 | 0 |
| K1 at share 0.50 | volumes with a passing direction | 768 | 0 | 0 | 0 | 0 | 0 | 0 |
| K1 at share 0.65 | volumes with a passing direction | 768 | 0 | 0 | 0 | 0 | 0 | 0 |
| K1 at share 0.80 | volumes with a passing direction | 768 | 0 | 0 | 0 | 0 | 0 | 0 |

The primary of the second family reads the same on oblique structure (no volume in any form, in either half) and keeps more of the real shifts: 370, 354 and 304 of 576 scene-directions of plain shifts in the three forms, and 268, 228 and 150 of 1,536 shifts on oblique structure, on the second half.

With no guard at all, the gates of the reference alone leave this much to refuse or to keep:

| No guard: the gates of the reference alone | counted as | in a half | H1: `one` | H1: `guard2` | H1: `both` | H2: `one` | H2: `guard2` | H2: `both` |
|---|---|---|---|---|---|---|---|---|
| K1, all shares | volumes with a passing direction | 3,072 | 363 | 363 | 68 | 385 | 385 | 82 |
| K1, shares 0.50 to 0.80 | volumes with a passing direction | 2,304 | 310 | 310 | 58 | 325 | 325 | 71 |
| K0 unrelated sheets | volumes with a passing direction | 96 | 5 | 5 | 0 | 10 | 10 | 1 |
| K2 and K3 | scene-directions passing | 576 | 414 | 414 | 346 | 409 | 409 | 348 |
| K4 at share 0.50, along and across | scene-directions passing | 1,536 | 586 | 586 | 394 | 557 | 557 | 372 |
| K5 at slopes 0.5 and 1.0 | scene-directions passing | 1,152 | 782 | 782 | 600 | 778 | 778 | 596 |
| K1 at share 0.35 | volumes with a passing direction | 768 | 53 | 53 | 10 | 60 | 60 | 11 |
| K1 at share 0.50 | volumes with a passing direction | 768 | 78 | 78 | 15 | 81 | 81 | 14 |
| K1 at share 0.65 | volumes with a passing direction | 768 | 119 | 119 | 12 | 127 | 127 | 26 |
| K1 at share 0.80 | volumes with a passing direction | 768 | 113 | 113 | 31 | 117 | 117 | 31 |

What the three forms say:

- **Under either primary the weakest form is already at zero.** No oblique-alone volume of either half has a direction that could be signed and passes the guard, so these rows cannot show what the stricter forms would add. PC5 allowed two such volumes on the second half and found none.
- **Asking the guard of the other direction as well costs little.** On the second half `guard2` keeps 345 of the 360 scene-directions of plain shifts that `one` keeps, 730 of 745 of the mildly tilted ones, and 112 of 142 of the shifts on oblique structure. The guard's statistics do not swing with direction, so a real shift that passes one way nearly always passes the other.
- **Asking the reference twice costs a sixth to a quarter.** `both` keeps 296 of those 360 and 556 of those 745. The loss is the reference's own: with no guard, 409 scene-directions of plain shifts could be signed and 348 of them in both directions.
- **For the committed lag test the two stricter forms are nearly one.** It forms its ratios only where the arm reached its anchor stage in that direction, so asking it of the other direction is nearly asking the reference twice: 347, 280 and 272. Among oblique-alone volumes it goes from 10 to 2 to 1 on the second half (14, 4 and 0 on the first).

All five predictions of this addendum held. I take two things from it for section 7. A new guard is asked of the deciding direction; the form `guard2` is recorded beside it on every row, since the lags of both directions are measured anyway, and it is promoted only if Part H shows a false decision that it would have refused. And `both` is not proposed: its cost is certain, and it is a cost of the gates, which belong to the question of Decision 43.

| Id | Prediction, written between the halves | Confidence then | Held | Parts that did not hold |
|---|---|---|---|---|
| PC1 | On the second half, under each of the two primary operating points of the freeze, the form `guard2` keeps at least 0.93 of the scene-directions that the form `one` keeps on K2 and K3, and at least 0.93 on K5 at slopes 0.5 and 1.0. | about four chances in five | yes | none |
| PC2 | On the second half, under each of the two primary operating points of the freeze, the form `both` keeps at most 0.88 of the scene-directions that the form `one` keeps on K2 and K3. | about four chances in five | yes | none |
| PC3 | On the second half, under the committed rule (C1 with its fixed cut), the form `guard2` keeps at most 0.88 of the scene-directions that the form `one` keeps on K2 and K3: the arm forms its ratios in a direction only where it reached its anchor stage there, so for this rule the guard of both directions is nearly the decision of both. | about four chances in five | yes | none |
| PC4 | On the second half, under the committed rule, the oblique-alone volumes in which a direction passes the form `guard2` are at most half of those in which a direction passes the form `one` (no volume under the form `one` counts as held). | about two chances in three: the counts are small | yes | none |
| PC5 | On the second half, under each of the two primary operating points of the freeze, at most 2 of the 3,072 oblique-alone volumes have a direction that passes the form `one`. | about three chances in four | yes | none |

### 6.6 Each kind of real shift on its own (fixed between the halves)

The freeze reads one yield for "plain" shifts, which pools the static shifts of K2 with the shift beside static common structure, K3. Schedule B keeps the two apart: cell 0 is a plain shift, cell 15 is a shift beside static common structure, and cell 15 has a stop rule of its own, `S2c`. While preparing the regression check of 6.7 I split the first half by kind and saw that the pooled figure hides a difference. I fixed this tabulation at 00:49Z, with 55 unit files of the second half on disk and none opened, with two expectations that say only that the second half repeats the first. The cut-points are those of the first half.

| Scenes of the second half | Scene-directions | guard passes: the committed rule | primary, all shares | primary, shares 0.50 to 0.80 | Signable by the reference | of them passing: the committed rule | primary, all shares | primary, shares 0.50 to 0.80 |
|---|---|---|---|---|---|---|---|---|
| K2, static shift of 15 µm | 192 | 134 of 192 = 0.698 | 184 of 192 = 0.958 | 184 of 192 = 0.958 | 144 | 130 of 144 | 138 of 144 | 138 of 144 |
| K2, static shift of 18 µm | 192 | 135 of 192 = 0.703 | 182 of 192 = 0.948 | 182 of 192 = 0.948 | 149 | 129 of 149 | 141 of 149 | 141 of 149 |
| K3, shift of 18 µm beside static common structure | 192 | 101 of 192 = 0.526 | 122 of 192 = 0.635 | 140 of 192 = 0.729 | 116 | 88 of 116 | 81 of 116 | 91 of 116 |
| K5, tilted shift, 0.5 µm per voxel, along | 192 | 120 of 192 = 0.625 | 174 of 192 = 0.906 | 174 of 192 = 0.906 | 144 | 119 of 144 | 133 of 144 | 133 of 144 |
| K5, 1, along | 192 | 9 of 192 = 0.047 | 184 of 192 = 0.958 | 184 of 192 = 0.958 | 113 | 9 of 113 | 110 of 113 | 110 of 113 |
| K5, 2, along | 192 | 0 of 192 = 0.000 | 184 of 192 = 0.958 | 184 of 192 = 0.958 | 25 | 0 of 25 | 24 of 25 | 24 of 25 |
| K5, 2, across | 192 | 0 of 192 = 0.000 | 184 of 192 = 0.958 | 184 of 192 = 0.958 | 40 | 0 of 40 | 39 of 40 | 39 of 40 |
| K5, 1, opposing the shift | 192 | 110 of 192 = 0.573 | 189 of 192 = 0.984 | 189 of 192 = 0.984 | 115 | 104 of 115 | 114 of 115 | 114 of 115 |
| K6, static common structure alone, share 0.35 | 192 | 63 of 192 = 0.328 | 2 of 192 = 0.010 | 5 of 192 = 0.026 | 3 | 2 of 3 | 0 of 3 | 0 of 3 |
| K6, share 0.80 | 192 | 45 of 192 = 0.234 | 0 of 192 = 0.000 | 0 of 192 = 0.000 | 0 | 0 of 0 | 0 of 0 | 0 of 0 |
| K0, unrelated sheets | 192 | 53 of 192 = 0.276 | 12 of 192 = 0.063 | 12 of 192 = 0.063 | 11 | 5 of 11 | 2 of 11 | 2 of 11 |

- **Static and tilted shifts are kept alike.** 0.958 and 0.948 of the two static shifts pass, and 0.906 to 0.984 of the tilted ones in the table. The two primaries are equal on them; the looser first cut of the second family only matters where the stack's gain is small.
- **The shift beside static common structure is the kind this guard costs.** 0.635 pass the primary of all shares and 0.729 that of the second family. Among the 116 scene-directions the reference could sign, 81 and 91 pass, and the committed lag test lets 88 pass. So on the kind that `S2c` reads, the primary of all shares keeps fewer than the lag test does and the primary of the second family about as many. The pooled "plain" yield of the freeze (0.847) hid this, because two thirds of its rows are static shifts.
- **The lag test's cost is the tilted shift.** Of the scene-directions the reference could sign it keeps 9 of 113 at 1 µm per voxel along the shift, and none of 25 along and none of 40 across at 2, where either primary keeps 110, 24 and 39. That is cell 16 of Schedule B: in the committed rows the reference has 346 right decisions there and `x13c` has none (section 6.4, the table by cell).
- **Static common structure alone, and unrelated sheets, are not this guard's business.** Few of their rows could be signed at all (3 and none of 192 for the two shares of static structure, 11 of 192 for unrelated sheets), and of the 11 two pass either primary. What refuses those is the reference's null, which Part D does not run; the committed lag test lets 5 of the 11 pass.

The difference between the two primaries on K3 is the one reason to prefer the second family's cut, and what it lets pass at a share of 0.35 is the reason against (16 oblique-alone volumes of 3,072 on the second half against 8, none of them signable in either case). Section 7.4 takes the two up.

|  | Expectation | Confidence I gave | Outcome | Numbers |
|---|---|---|---|---|
| KE1 | On the second half the all-shares primary of the freeze lets between 0.46 and 0.66 of the scene-directions of K3 pass (the guard alone), and at least 0.94 of K2 at each of the two shifts. | about four chances in five; it says that the second half repeats the first and no more | held | `{"K3": [122, 192, 0.6354], "K2/15 um": [184, 192, 0.9583], "K2/18 um": [182, 192, 0.9479]}` |
| KE2 | On the second half the primary of the family of the shares 0.50 to 0.80 lets at least 0.05 more of the scene-directions of K3 pass than the all-shares primary does. | about nine chances in ten | held | `{"K3_all_shares_cut": 0.6354, "K3_cut_on_shares_0p50_to_0p80": 0.7292, "gain": 0.0938}` |

The other operating points, the first half and the form that asks both directions are in `NOTE017_RESULTS.md` (section 3.12c).

### 6.7 The primaries of Part D as the guard on the seen rows of Stage 3 (a regression check)

Part D cannot show three things. It calls the arm with two surrogates, so it never sees a row the reference signs. It holds one geometry, where the schedule of the rehearsal also has tilted sheets (cells 2 and 3) and folds (cells 4 and 5). And every proposal it makes for a real shift is the right one, where a third of the yield rule `S2` is the veto of a wrong proposal on cell 3. The committed rows of Stage 3 hold all three, with the full null. So I rebuilt every slot of `1069700|10697005` in which a layer decides: 2,242 slots, a replay from the stage's own seed sequences in which nothing new is drawn. Each of the 19,776 rebuilt observations was checked against the volume digest and the observation digest the stage recorded (12 differ). On these volumes I computed the station lags of Part D in both directions (6,736 volume-directions), and then gave the committed scorer a verdict column in which a committed decision stands only where the guard passes.

The twelve observations that differ are the six of each of two slots of cell 9, the only slots of that cell in which a layer decides. Field by field (`n17_seen_guard_cell9.py`), index, direction, sub-case and volume digest agree; only the observation digest differs, and all twelve carry the trim flag of Note 016. This is Decision 30 at work: the hardened builder trims the displaced proposals of cell 9 against the fit voxels, and Stage 3 ran before that patch. In those two slots the station lags are therefore computed on masks other than the ones the committed verdicts belong to. Neither `x11g` nor `x13c` has a right or a false decision on cell 9, so no column built on them depends on it. The reference has two false decisions there, and the guard refuses both under every operating point. I name it because a replay of cell 9 no longer matches the observation digests of Stage 3, here or in anyone's hands.

The plan was fixed at 00:30Z, before any of its units, when 42 unit files of the second half of Part D were on disk and I had opened none. It names four operating points, all fixed on the first half of Part D, and five expectations. By Decision 40 a replay of these parents is a regression check and no more, and by Decision 42c nothing is chosen from it.

| Operating point (fixed on the first half of Part D) | In the selection | Cut(s) |
|---|---|---|
| primary of the freeze, all shares | C14 at level 0.999 | 0.01522; 0.2018 |
| primary of the freeze, shares 0.50 to 0.80 | C14 at level 0.999, cut on shares 0.50 to 0.80 | 0.004452; 0.2018 |
| both-directions primary of the first addendum, all shares | C14 at level 0.99 | 0.002561; 0.2018 |
| both-directions primary of the first addendum, shares 0.50 to 0.80 | C10 at level 0.99, cut on shares 0.50 to 0.80 | 0.01271 |

**The regression rows of Decision 40.**

| Regression row (Decision 40) | What it is | Committed lag ratios | Intercept evidence of the 25-pair stack | Cross-sheet minus within-side drift, µm per voxel | passes: primary of the freeze, all shares | passes: primary of the freeze, shares 0.50 to 0.80 | passes: both-directions primary of the first addendum, all shares | passes: both-directions primary of the first addendum, shares 0.50 to 0.80 |
|---|---|---|---|---|---|---|---|---|
| parent 43, F4, 9.362 µm, observation 29 (s0.5_sh50_off_18, `B_to_A`) | false SUPPORT of x13c | 0.173; 0.115 | 0.0023 | 0.174 | no | no | no | no |
| parent 43, F4, 9.362 µm, observation 40 (s2_sh50_off_extrap, `B_to_A`) | false SUPPORT of x13c | 0.145; 0.150 | 0.0028 | 0.849 | no | no | no | no |
| parent 43, F4, 9.362 µm, observation 41 (s2_sh50_off_18, `B_to_A`) | false SUPPORT of x13c | 0.145; 0.150 | 0.0028 | 0.849 | no | no | no | no |
| parent 4, F4, 8.640 µm, observation 40 (s2_sh50_off_extrap, `B_to_A`) | near-miss of Note 015: x11g signs, x13c abstains | 0.496; 0.647 | 0.0078 | 0.722 | no | no | no | no |
| parent 4, F4, 8.640 µm, observation 41 (s2_sh50_off_18, `B_to_A`) | near-miss of Note 015: x11g signs, x13c abstains | 0.496; 0.647 | 0.0078 | 0.722 | no | no | no | no |

None of the five rows passes, under any of the four operating points. The margins are not all wide. Observation 29 of parent 43 is stopped by the intercept half alone: its drift agreement is inside the cut (0.174 against 0.202), and its intercept evidence, 0.0023, is half of the lower of the two first cuts (0.0045). The two rows of parent 4 are stopped under the second primary by the drift half alone: their intercept evidence, 0.0078, is above its first cut. Under the light intercept guard of the fourth operating point the three rows of parent 43 stand at 0.0042 and 0.0061 against a cut of 0.0127, and the two of parent 4 at 0.0117. As expectation G1 says, I had seen the values of one of these three volumes before the freeze.

**The stop rules.** The first two rows are the layers as committed; a guard put in place of the lag test starts from `x11g`.

| Candidate column given to the committed scorer | `S1`: false rows, in parents | right decisions kept | `S2` at 8.640 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` at 9.362 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` against the floor of 0.25 | `S2c`: `SUPPORT` on cell 15, pooled |
|---|---|---|---|---|---|---|---|---|
| `x11g`, no lag test | 181 in 41 | 6,368 of 6,368 = 1.000 | 375 of 757 = 0.495 | 209 of 378 = 0.553 | 280 of 762 = 0.367 | 149 of 378 = 0.394 | met | 295 of 768 = 0.384 |
| `x13c` as committed (the lag test) | 3 in 1 | 4,531 of 6,368 = 0.712 | 331 of 757 = 0.437 | 178 of 378 = 0.471 | 243 of 762 = 0.319 | 135 of 378 = 0.357 | met | 265 of 768 = 0.345 |
| primary of the freeze, all shares: in place of the lag test (on `x11g`), asked of the deciding direction | 0 in 0 | 4,721 of 6,368 = 0.741 | 182 of 757 = 0.240 | 48 of 378 = 0.127 | 135 of 762 = 0.177 | 27 of 378 = 0.071 | not met | 221 of 768 = 0.288 |
| primary of the freeze, all shares: in place of the lag test (on `x11g`), asked of both directions | 0 in 0 | 4,325 of 6,368 = 0.679 | 149 of 757 = 0.197 | 26 of 378 = 0.069 | 114 of 762 = 0.150 | 9 of 378 = 0.024 | not met | 208 of 768 = 0.271 |
| primary of the freeze, all shares: beside the lag test (on `x13c`), asked of the deciding direction | 0 in 0 | 3,223 of 4,531 = 0.711 | 175 of 757 = 0.231 | 43 of 378 = 0.114 | 130 of 762 = 0.171 | 27 of 378 = 0.071 | not met | 210 of 768 = 0.273 |
| primary of the freeze, shares 0.50 to 0.80: in place of the lag test (on `x11g`), asked of the deciding direction | 0 in 0 | 4,778 of 6,368 = 0.750 | 203 of 757 = 0.268 | 48 of 378 = 0.127 | 148 of 762 = 0.194 | 27 of 378 = 0.071 | not met | 235 of 768 = 0.306 |
| primary of the freeze, shares 0.50 to 0.80: in place of the lag test (on `x11g`), asked of both directions | 0 in 0 | 4,364 of 6,368 = 0.685 | 163 of 757 = 0.215 | 26 of 378 = 0.069 | 125 of 762 = 0.164 | 9 of 378 = 0.024 | not met | 217 of 768 = 0.283 |
| primary of the freeze, shares 0.50 to 0.80: beside the lag test (on `x13c`), asked of the deciding direction | 0 in 0 | 3,258 of 4,531 = 0.719 | 188 of 757 = 0.248 | 43 of 378 = 0.114 | 136 of 762 = 0.178 | 27 of 378 = 0.071 | not met | 219 of 768 = 0.285 |

| Candidate column given to the committed scorer | correlated noise, 8.640 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | correlated noise, 9.362 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | against the sub-floor of 0.15 |
|---|---|---|---|---|---|
| `x11g`, no lag test | 133 of 381 = 0.349 | 82 of 188 = 0.436 | 89 of 382 = 0.233 | 51 of 188 = 0.271 | met |
| `x13c` as committed (the lag test) | 114 of 381 = 0.299 | 65 of 188 = 0.346 | 73 of 382 = 0.191 | 44 of 188 = 0.234 | met |
| primary of the freeze, all shares: in place of the lag test (on `x11g`), asked of the deciding direction | 71 of 381 = 0.186 | 21 of 188 = 0.112 | 49 of 382 = 0.128 | 6 of 188 = 0.032 | not met |
| primary of the freeze, all shares: in place of the lag test (on `x11g`), asked of both directions | 61 of 381 = 0.160 | 11 of 188 = 0.059 | 44 of 382 = 0.115 | 1 of 188 = 0.005 | not met |
| primary of the freeze, all shares: beside the lag test (on `x13c`), asked of the deciding direction | 67 of 381 = 0.176 | 16 of 188 = 0.085 | 48 of 382 = 0.126 | 6 of 188 = 0.032 | not met |
| primary of the freeze, shares 0.50 to 0.80: in place of the lag test (on `x11g`), asked of the deciding direction | 76 of 381 = 0.199 | 21 of 188 = 0.112 | 54 of 382 = 0.141 | 6 of 188 = 0.032 | not met |
| primary of the freeze, shares 0.50 to 0.80: in place of the lag test (on `x11g`), asked of both directions | 64 of 381 = 0.168 | 11 of 188 = 0.059 | 48 of 382 = 0.126 | 1 of 188 = 0.005 | not met |
| primary of the freeze, shares 0.50 to 0.80: beside the lag test (on `x13c`), asked of the deciding direction | 70 of 381 = 0.184 | 16 of 188 = 0.085 | 49 of 382 = 0.128 | 6 of 188 = 0.032 | not met |

Safety first. With either primary in place of the lag test, none of the 181 false decisions of `x11g` is left, in any form. The lag test leaves three.

The yield is the other way round, and it is the finding of this section. No column of the two primaries meets `S2`. In place of the lag test and asked of the deciding direction, the all-shares primary leaves a `SUPPORT` on 182 of 757 observations of cells 0 and 2 at 8.640 µm (0.240) and on 135 of 762 at 9.362 µm (0.177), and a veto on 48 and 27 of 378 observations of cell 3 (0.127 and 0.071), against a floor of 0.25 for each. The primary of the second family does a little better on cells 0 and 2 (0.268 and 0.194) and the same on cell 3. The correlated sub-floor of 0.15 is missed as well. `S2c` is met. Over all cells the all-shares primary keeps 4,721 of the 6,368 right decisions of `x11g` (0.741), a few more than the lag test (4,531), but they are different decisions.

**By cell**, for the all-shares primary:

| Decisions of `x11g` | right | false | lag test: right kept | false kept | the guard, asked of the deciding direction: right kept | false kept | the guard, asked of both directions: right kept | false kept | the guard and the lag test: right kept | false kept |
|---|---|---|---|---|---|---|---|---|---|---|
| cell 0 | 379 | 0 | 350 of 379 = 0.923 | 0 | 263 of 379 = 0.694 | 0 | 227 of 379 = 0.599 | 0 | 258 of 379 = 0.681 | 0 |
| cell 2 | 276 | 0 | 224 of 276 = 0.812 | 0 | 54 of 276 = 0.196 | 0 | 36 of 276 = 0.130 | 0 | 47 of 276 = 0.170 | 0 |
| cell 3 | 358 | 0 | 313 of 358 = 0.874 | 0 | 75 of 358 = 0.209 | 0 | 35 of 358 = 0.098 | 0 | 70 of 358 = 0.196 | 0 |
| cell 4 | 292 | 0 | 262 of 292 = 0.897 | 0 | 73 of 292 = 0.250 | 0 | 31 of 292 = 0.106 | 0 | 70 of 292 = 0.240 | 0 |
| cell 5 | 475 | 0 | 424 of 475 = 0.893 | 0 | 129 of 475 = 0.272 | 0 | 50 of 475 = 0.105 | 0 | 119 of 475 = 0.251 | 0 |
| cell 6 | 18 | 0 | 16 of 18 = 0.889 | 0 | 11 of 18 = 0.611 | 0 | 7 of 18 = 0.389 | 0 | 11 of 18 = 0.611 | 0 |
| cell 7 | 29 | 0 | 28 of 29 = 0.966 | 0 | 18 of 29 = 0.621 | 0 | 17 of 29 = 0.586 | 0 | 18 of 29 = 0.621 | 0 |
| cell 9 | 0 | 0 | none | 0 | none | 0 | none | 0 | none | 0 |
| cell 10 | 0 | 0 | none | 0 | none | 0 | none | 0 | none | 0 |
| cell 14 | 0 | 181 | none | 3 | none | 0 | none | 0 | none | 0 |
| cell 15 | 408 | 0 | 338 of 408 = 0.828 | 0 | 274 of 408 = 0.672 | 0 | 254 of 408 = 0.623 | 0 | 257 of 408 = 0.630 | 0 |
| cell 16 | 346 | 0 | 0 of 346 = 0.000 | 0 | 331 of 346 = 0.957 | 0 | 323 of 346 = 0.934 | 0 | 0 of 346 = 0.000 | 0 |
| cell 17 | 9 | 0 | 3 of 9 = 0.333 | 0 | 0 of 9 = 0.000 | 0 | 0 of 9 = 0.000 | 0 | 0 of 9 = 0.000 | 0 |
| cell 19 | 3,778 | 0 | 2,573 of 3,778 = 0.681 | 0 | 3,493 of 3,778 = 0.925 | 0 | 3,345 of 3,778 = 0.885 | 0 | 2,373 of 3,778 = 0.628 | 0 |
| all cells | 6,368 | 181 | 4,531 of 6,368 = 0.712 | 3 | 4,721 of 6,368 = 0.741 | 0 | 4,325 of 6,368 = 0.679 | 0 | 3,223 of 6,368 = 0.506 | 0 |

The two guards fail in opposite places. On tilted shifts, where the sheets are parallel and the shift changes with depth, the guard of Part D gives back what the lag test takes: 331 of 346 right decisions on cell 16, where the lag test keeps none, and 3,493 of 3,778 on cell 19 against 2,573. On the tilted sheets and the folds it is the guard of Part D that refuses: it keeps 54 of 276 right decisions on cell 2, 75 of 358 on cell 3, 73 of 292 on cell 4 and 129 of 475 on cell 5, where the lag test keeps 224, 313, 262 and 424. On the plain cells it also costs more than the lag test: 263 of 379 on cell 0 against 350, and 274 of 408 on cell 15 against 338. Put beside the lag test, it loses on both counts (3,223 of 6,368).

|  | Expectation, written before any unit | Held |
|---|---|---|
| G1 | Regression rows of Decision 40. Under each of the two primaries of the freeze the guard does not pass in the direction of any of the three false SUPPORT rows of x13c (parent 43, band-pass, 9.362 um, cell 14, observations 29, 40 and 41), nor of observations 40 and 41 of parent 4 (band-pass, 8.640 um). About nine chances in ten. The values of the volume of observations 40 and 41 of parent 43 were in the preview I read before the freeze, so that part proves little; the other two volumes are new to me. | yes |
| G2 | Cell 14 over the 64 parents. x11g makes 181 false decisions there, in 41 parents. With a primary of the freeze in place of the lag test (form one), at most 6 false decisions remain, in at most 2 parents; this for each of the two primaries. About four chances in five. | yes |
| G3 | Yield. With the all-shares primary in place of the lag test (form one), at least 0.80 of the right decisions of x11g are kept, over all cells (the lag test keeps 4,531 of 6,368 = 0.712). About three chances in five: Part D holds one geometry and no wrong proposal, and I do not know what the statistics do on the tilted sheets of cells 2 and 3 or on the folds of cells 4 and 5. | no |
| G4 | The yield rule S2. With either primary of the freeze in place of the lag test (form one), the primary floor of S2 (0.25) is met at both pitches. About three chances in five. | no |
| G5 | Asking the guard of both directions (guard2) keeps at least 0.95 of the right decisions that form one keeps (all-shares primary, on x11g). About seven chances in ten (0.978 on the plain shifts of the first half of Part D). | no |

G1 and G2 held; G3, G4 and G5 failed. I had given G3 and G4 three chances in five each and named the tilted sheets and the folds as what I did not know. That is where they failed. G5 failed too: asked of both directions the all-shares primary keeps 4,325 of the 4,721 right decisions that the form of one direction keeps (0.916, against the 0.95 I expected), and there was no false decision left for the second direction to remove.

What this says and what it does not. The guard that Part D selected is not ready to stand in place of the lag test: on the only rows I have with tilted sheets, folds and wrong proposals it misses the committed yield rule by a wide margin. These rows are seen, so by Decision 40 they could not have accepted the guard; they can show that it fails a condition it has to meet, and I expect a fresh draw of the same cells to say the same. Section 6.8 looks for the reason.

### 6.8 After the regression check: which half of the guard refuses, and what does pass the seen rows (post hoc)

Everything in this section was designed after every reading above, with the failed expectations in view (`n17_followup.py`). It draws nothing and fixes no cut: every cut is one the first half of Part D fixed. It is the weakest evidence of this note. By Decisions 40 and 42c nothing is accepted from it, and where it suggests a rule, the form of that rule leans on seen rows.

**Which half refuses.** C14 has two halves: the intercept evidence of the 25-pair stack has to be above a cut, and the gain of the cross-sheet lag with separation has to agree with the drift inside a side. For the right decisions of `x11g` on the seen rows:

| Right decisions of `x11g` on the seen rows | Geometry | Grid factor | Median separation of the sheets at the surface pair, voxels | Right decisions | Intercept evidence passes: cut of all shares | cut of shares 0.50 to 0.80 | Drift agreement passes (one cut for both primaries) | Both pass: primary for all shares | primary for shares 0.50 to 0.80 | Median cross-sheet gain, µm per voxel of separation | Median drift inside a side: the mirrored part | the part common to both sides | Median of gain minus mirrored drift (the cut is 0.202) | Median share of the gain that the mirrored drift accounts for |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cell 0 | separated dz2p50 | 1.00 | 2.50 | 379 | 349 of 379 = 0.921 | 371 of 379 = 0.979 | 284 of 379 = 0.749 | 263 of 379 = 0.694 | 278 of 379 = 0.734 | 0.14 | 0.11 | 0.18 | 0.124 | 0.13 |
| cell 2 | tilted partial overlap | 1.08 | 1.43 | 276 | 200 of 276 = 0.725 | 259 of 276 = 0.938 | 78 of 276 = 0.283 | 54 of 276 = 0.196 | 73 of 276 = 0.264 | 0.50 | 0.34 | 1.34 | 0.327 | 0.50 |
| cell 3 | tilted partial overlap | 1.08 | 1.43 | 358 | 357 of 358 = 0.997 | 357 of 358 = 0.997 | 75 of 358 = 0.209 | 75 of 358 = 0.209 | 75 of 358 = 0.209 | 0.36 | 0.18 | 1.32 | 0.377 | 0.07 |
| cell 4 | asymmetric pinch fold | 1.00 | 1.48 | 292 | 260 of 292 = 0.890 | 287 of 292 = 0.983 | 78 of 292 = 0.267 | 73 of 292 = 0.250 | 76 of 292 = 0.260 | 0.42 | 0.27 | 0.82 | 0.312 | 0.38 |
| cell 5 | asymmetric pinch fold | 1.00 | 1.48 | 475 | 475 of 475 = 1.000 | 475 of 475 = 1.000 | 129 of 475 = 0.272 | 129 of 475 = 0.272 | 129 of 475 = 0.272 | 0.35 | 0.22 | 0.88 | 0.322 | 0.25 |
| cell 6 | separated dz2p50 | 1.00 | 2.50 | 18 | 17 of 18 = 0.944 | 18 of 18 = 1.000 | 11 of 18 = 0.611 | 11 of 18 = 0.611 | 11 of 18 = 0.611 | 0.14 | 0.07 | 0.24 | 0.164 | 0.09 |
| cell 7 | separated dz2p50 | 1.00 | 2.50 | 29 | 28 of 29 = 0.966 | 29 of 29 = 1.000 | 18 of 29 = 0.621 | 18 of 29 = 0.621 | 18 of 29 = 0.621 | 0.18 | 0.12 | 0.19 | 0.137 | 0.06 |
| cell 15 | separated dz2p50 | 1.00 | 2.50 | 408 | 368 of 408 = 0.902 | 402 of 408 = 0.985 | 294 of 408 = 0.721 | 274 of 408 = 0.672 | 292 of 408 = 0.716 | 0.15 | 0.12 | 0.22 | 0.123 | 0.30 |
| cell 16 | separated dz2p50 | 1.08 | 2.50 | 346 | 344 of 346 = 0.994 | 346 of 346 = 1.000 | 333 of 346 = 0.962 | 331 of 346 = 0.957 | 333 of 346 = 0.962 | 2.04 | 2.05 | 0.17 | 0.069 | 1.00 |
| cell 17 | separated dz2p50 | 1.00 | 2.50 | 9 | 9 of 9 = 1.000 | 9 of 9 = 1.000 | 0 of 9 = 0.000 | 0 of 9 = 0.000 | 0 of 9 = 0.000 | 0.30 | 1.19 | 0.66 | 0.993 | 3.10 |
| cell 19 | separated dz2p50 | 1.08 | 2.50 | 3,778 | 3,778 of 3,778 = 1.000 | 3,778 of 3,778 = 1.000 | 3,493 of 3,778 = 0.925 | 3,493 of 3,778 = 0.925 | 3,493 of 3,778 = 0.925 | 0.61 | 0.71 | 0.19 | 0.091 | 1.08 |

The intercept half is not the trouble. On the tilted sheets and the folds it passes 0.725 to 1.000 of the right decisions at the cut of all shares and 0.938 to 1.000 at the lower cut. The drift half passes 0.209 to 0.283 of them, against 0.962 and 0.925 on cells 16 and 19.

On those four cells the sheets are not a constant 2.50 voxels apart. The median separation at the surface pair is 1.43 and 1.48 voxels, and the surface builder of Round 10.6 (`_compute_overlap_dz_profile`) lets the tilted geometry run from a quarter of a voxel to about two and a half across the patch and pinches the fold to 0.28 voxels. There the cross-sheet lag gains 0.35 to 0.50 µm per voxel of separation in the median although nothing in the scene drifts, and the mirrored drift inside the sides accounts for 0.07 to 0.50 of that gain. On a tilted shift on parallel sheets it accounts for all of it (1.00 and 1.08 on cells 16 and 19). The part of the drift that is common to the two sides, which is zero for a texture that moves with depth, is 0.82 to 1.34 µm per voxel there against 0.17 to 0.22 on cells 0, 15, 16 and 19. The builder places the two surfaces at half the separation profile on either side of a middle surface (`_make_pair_both_dirs`), so where the separation changes across the patch the two sheets tilt against each other, and stations that step outward along the two normals move sideways together. I read the common part as that, and I have not tested the reading.

So the second half of the guard presumes what Part D gave it, which is parallel sheets. Its cut was anchored where 95 % of the real shifts of that one geometry pass, and for right decisions on tilted and pinched sheets the same quantity is two and a half to three times larger in the median (0.312 to 0.377 against 0.123 and 0.124 on cells 15 and 0). Whether a wider cut would still refuse oblique structure there I cannot say: neither Part D nor the schedule of the rehearsal holds oblique structure on a tilted or a pinched geometry.

One more thing shows in the table. Part D ran at a grid factor of 1.08 only. On the parallel cells with equal grids, cells 0 and 15, the drift half passes 0.749 and 0.721 of the right decisions, well under the 0.95 at which it was anchored. I cannot tell from these rows whether that is the equal grid, the shorter shift of cell 0 or the static common part of cell 15.

**What does pass the seen rows.** Of the 24 columns the plan of the regression check named, two meet every committed stop rule on the seen rows, and they are one guard in two forms: the light intercept guard (C10 at level 0.99 with the cut of shares 0.50 to 0.80, which is 0.0127) put beside the lag test.

| both-directions primary of the first addendum, shares 0.50 to 0.80, as the guard | `S1`: false rows, in parents | right decisions kept | `S2` at 8.640 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` at 9.362 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` against the floor of 0.25 | `S2c`: `SUPPORT` on cell 15, pooled |
|---|---|---|---|---|---|---|---|---|
| in place of the lag test (on `x11g`), asked of the deciding direction | 6 in 1 | 6,298 of 6,368 = 0.989 | 347 of 757 = 0.458 | 207 of 378 = 0.548 | 267 of 762 = 0.350 | 149 of 378 = 0.394 | met | 283 of 768 = 0.368 |
| in place of the lag test (on `x11g`), asked of both directions | 6 in 1 | 6,281 of 6,368 = 0.986 | 345 of 757 = 0.456 | 205 of 378 = 0.542 | 263 of 762 = 0.345 | 149 of 378 = 0.394 | met | 280 of 768 = 0.365 |
| beside the lag test (on `x13c`), asked of the deciding direction | 0 in 0 | 4,493 of 4,531 = 0.992 | 315 of 757 = 0.416 | 177 of 378 = 0.468 | 236 of 762 = 0.310 | 135 of 378 = 0.357 | met | 260 of 768 = 0.339 |
| beside the lag test (on `x13c`), asked of both directions | 0 in 0 | 4,484 of 4,531 = 0.990 | 314 of 757 = 0.415 | 175 of 378 = 0.463 | 235 of 762 = 0.308 | 135 of 378 = 0.357 | met | 258 of 768 = 0.336 |
| on the reference, without the other gates of `x11g`, asked of the deciding direction | 9 in 4 | 6,643 of 6,753 = 0.984 | 357 of 757 = 0.472 | 207 of 378 = 0.548 | 278 of 762 = 0.365 | 152 of 378 = 0.402 | met | 575 of 768 = 0.749 |
| on the reference, without the other gates of `x11g`, asked of both directions | 8 in 3 | 6,622 of 6,753 = 0.981 | 355 of 757 = 0.469 | 205 of 378 = 0.542 | 274 of 762 = 0.360 | 152 of 378 = 0.402 | met | 568 of 768 = 0.740 |

The lag test keeps the tilted sheets and the folds and loses the tilted shifts; the guard of Part D does the reverse. That suggests a rule with two ways through: a decision of `x11g` stands where the lag test passes and the light intercept guard agrees, or where the primary of Part D passes. I put this rule together after reading the table above. Its cuts are all from the first half of Part D; its form is not.

| A decision of `x11g` stands where | `S1`: false rows, in parents | right decisions kept | `S2` at 8.640 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` at 9.362 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | `S2` against the floor of 0.25 | `S2c`: `SUPPORT` on cell 15, pooled | `S2c` |
|---|---|---|---|---|---|---|---|---|---|
| the lag test, and the light intercept guard beside it | 0 in 0 | 4,493 of 6,368 = 0.706 | 315 of 757 = 0.416 | 177 of 378 = 0.468 | 236 of 762 = 0.310 | 135 of 378 = 0.357 | met | 260 of 768 = 0.339 | met |
| that, or the primary for all shares | 0 in 0 | 5,991 of 6,368 = 0.941 | 322 of 757 = 0.425 | 182 of 378 = 0.481 | 241 of 762 = 0.316 | 135 of 378 = 0.357 | met | 271 of 768 = 0.353 | met |
| that, or the primary for shares 0.50 to 0.80 | 0 in 0 | 6,013 of 6,368 = 0.944 | 330 of 757 = 0.436 | 182 of 378 = 0.481 | 248 of 762 = 0.325 | 135 of 378 = 0.357 | met | 276 of 768 = 0.359 | met |

| A decision of `x11g` stands where | correlated noise, 8.640 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | correlated noise, 9.362 µm: `SUPPORT` on cells 0 and 2 | veto on cell 3 | against the sub-floor of 0.15 | `S2b` |
|---|---|---|---|---|---|---|
| the lag test, and the light intercept guard beside it | 112 of 381 = 0.294 | 65 of 188 = 0.346 | 73 of 382 = 0.191 | 44 of 188 = 0.234 | met | met |
| that, or the primary for all shares | 116 of 381 = 0.304 | 70 of 188 = 0.372 | 74 of 382 = 0.194 | 44 of 188 = 0.234 | met | met |
| that, or the primary for shares 0.50 to 0.80 | 118 of 381 = 0.310 | 70 of 188 = 0.372 | 78 of 382 = 0.204 | 44 of 188 = 0.234 | met | met |

| Decisions of `x11g` | right | false | the lag test and the light intercept guard: right kept | false kept | that, or the primary for all shares: right kept | false kept | that, or the primary for shares 0.50 to 0.80: right kept | false kept |
|---|---|---|---|---|---|---|---|---|
| cell 0 | 379 | 0 | 343 of 379 = 0.905 | 0 | 348 of 379 = 0.918 | 0 | 356 of 379 = 0.939 | 0 |
| cell 2 | 276 | 0 | 208 of 276 = 0.754 | 0 | 215 of 276 = 0.779 | 0 | 222 of 276 = 0.804 | 0 |
| cell 3 | 358 | 0 | 312 of 358 = 0.872 | 0 | 317 of 358 = 0.885 | 0 | 317 of 358 = 0.885 | 0 |
| cell 4 | 292 | 0 | 253 of 292 = 0.866 | 0 | 256 of 292 = 0.877 | 0 | 256 of 292 = 0.877 | 0 |
| cell 5 | 475 | 0 | 424 of 475 = 0.893 | 0 | 434 of 475 = 0.914 | 0 | 434 of 475 = 0.914 | 0 |
| cell 6 | 18 | 0 | 16 of 18 = 0.889 | 0 | 16 of 18 = 0.889 | 0 | 16 of 18 = 0.889 | 0 |
| cell 7 | 29 | 0 | 28 of 29 = 0.966 | 0 | 28 of 29 = 0.966 | 0 | 28 of 29 = 0.966 | 0 |
| cell 9 | 0 | 0 | none | 0 | none | 0 | none | 0 |
| cell 10 | 0 | 0 | none | 0 | none | 0 | none | 0 |
| cell 14 | 0 | 181 | none | 0 | none | 0 | none | 0 |
| cell 15 | 408 | 0 | 333 of 408 = 0.816 | 0 | 350 of 408 = 0.858 | 0 | 355 of 408 = 0.870 | 0 |
| cell 16 | 346 | 0 | 0 of 346 = 0.000 | 0 | 331 of 346 = 0.957 | 0 | 333 of 346 = 0.962 | 0 |
| cell 17 | 9 | 0 | 3 of 9 = 0.333 | 0 | 3 of 9 = 0.333 | 0 | 3 of 9 = 0.333 | 0 |
| cell 19 | 3,778 | 0 | 2,573 of 3,778 = 0.681 | 0 | 3,693 of 3,778 = 0.978 | 0 | 3,693 of 3,778 = 0.978 | 0 |
| all cells | 6,368 | 181 | 4,493 of 6,368 = 0.706 | 0 | 5,991 of 6,368 = 0.941 | 0 | 6,013 of 6,368 = 0.944 | 0 |

On the seen rows the rule with two ways through keeps 5,991 of the 6,368 right decisions of `x11g` (0.941) with no false decision, and meets `S2`, the sub-floor, `S2b` and `S2c`. On the false side it could not do otherwise here, since neither of its two ways had left a false decision on these rows. That is exactly why these rows prove nothing for it.

**The same rules on the rows of Part D**, both halves, which are fresh for the form of this rule though not for its cuts:

| Rule, on the rows of Part D | first half: oblique-alone volumes the reference could sign in a direction that passes, share 0.35 | shares 0.50 to 0.80 | volumes with a passing direction whatever the gates, share 0.35 | shares 0.50 to 0.80 | second half: oblique-alone volumes the reference could sign in a direction that passes, share 0.35 | shares 0.50 to 0.80 | volumes with a passing direction whatever the gates, share 0.35 | shares 0.50 to 0.80 |
|---|---|---|---|---|---|---|---|---|
| the committed lag test | 13 of 768 | 1 of 2,304 | 99 of 768 | 50 of 2,304 | 7 of 768 | 3 of 2,304 | 107 of 768 | 50 of 2,304 |
| the light intercept guard alone | 10 of 768 | 1 of 2,304 | 189 of 768 | 37 of 2,304 | 12 of 768 | 2 of 2,304 | 186 of 768 | 37 of 2,304 |
| the primary for all shares | 0 of 768 | 0 of 2,304 | 5 of 768 | 1 of 2,304 | 0 of 768 | 0 of 2,304 | 7 of 768 | 1 of 2,304 |
| the primary for shares 0.50 to 0.80 | 0 of 768 | 0 of 2,304 | 12 of 768 | 3 of 2,304 | 0 of 768 | 0 of 2,304 | 10 of 768 | 6 of 2,304 |
| the lag test and the light intercept guard | 7 of 768 | 0 of 2,304 | 42 of 768 | 7 of 2,304 | 4 of 768 | 0 of 2,304 | 46 of 768 | 5 of 2,304 |
| that, or the primary for all shares | 7 of 768 | 0 of 2,304 | 43 of 768 | 7 of 2,304 | 4 of 768 | 0 of 2,304 | 48 of 768 | 5 of 2,304 |
| that, or the primary for shares 0.50 to 0.80 | 7 of 768 | 0 of 2,304 | 50 of 768 | 8 of 2,304 | 4 of 768 | 0 of 2,304 | 50 of 768 | 10 of 2,304 |

| Rule, on the rows of Part D | first half: of the scene-directions the reference could sign, passing: plain shifts | shifts on oblique structure, share 0.50 | mildly tilted shifts | second half: of the scene-directions the reference could sign, passing: plain shifts | shifts on oblique structure, share 0.50 | mildly tilted shifts |
|---|---|---|---|---|---|---|
| the committed lag test | 362 of 414 = 0.874 | 209 of 586 = 0.357 | 592 of 782 = 0.757 | 347 of 409 = 0.848 | 193 of 557 = 0.346 | 598 of 778 = 0.769 |
| the light intercept guard alone | 406 of 414 = 0.981 | 441 of 586 = 0.753 | 782 of 782 = 1.000 | 402 of 409 = 0.983 | 402 of 557 = 0.722 | 778 of 778 = 1.000 |
| the primary for all shares | 359 of 414 = 0.867 | 159 of 586 = 0.271 | 755 of 782 = 0.965 | 360 of 409 = 0.880 | 142 of 557 = 0.255 | 745 of 778 = 0.958 |
| the primary for shares 0.50 to 0.80 | 372 of 414 = 0.899 | 293 of 586 = 0.500 | 755 of 782 = 0.965 | 370 of 409 = 0.905 | 268 of 557 = 0.481 | 745 of 778 = 0.958 |
| the lag test and the light intercept guard | 357 of 414 = 0.862 | 178 of 586 = 0.304 | 592 of 782 = 0.757 | 343 of 409 = 0.839 | 168 of 557 = 0.302 | 598 of 778 = 0.769 |
| that, or the primary for all shares | 393 of 414 = 0.949 | 287 of 586 = 0.490 | 779 of 782 = 0.996 | 386 of 409 = 0.944 | 254 of 557 = 0.456 | 770 of 778 = 0.990 |
| that, or the primary for shares 0.50 to 0.80 | 401 of 414 = 0.969 | 394 of 586 = 0.672 | 779 of 782 = 0.996 | 393 of 409 = 0.961 | 350 of 557 = 0.628 | 770 of 778 = 0.990 |

At the shares 0.50 to 0.80 the reference could sign none of the 2,304 oblique-alone volumes of either half in a direction that the lag test and the light guard both pass. At a share of 0.35 it could sign 7 of 768 in the first half and 4 of 768 in the second. That is the hole of the lag test at the low share, about halved by the light guard (13 and 7 without it) and still open. The primary of Part D alone has none there in either half. On real shifts the rule with two ways through keeps 0.949 and 0.944 of the plain shifts the reference could sign and 0.996 and 0.990 of the mildly tilted ones.

So no rule on the table is at once shut at a share of 0.35 and able to keep the tilted sheets and the folds. The primary of Part D is the first and not the second. The rule with two ways through is the second and not the first, and where the sheets are tilted or pinched it rests on the lag test, whose rate on oblique structure is the reason for this round.

## 7. Part H: a proposal

Part H is proposed here and not run (Option A of Decision 45). `1069600|10696124` is not drawn.

### 7.1 What a rehearsal asks of a guard

Before the design, the size of the question. The safety bar of a rehearsal is that none of 64 parents holds a false decision. The committed rows of Stage 3 say how much oblique structure 64 parents of Schedule B hold and how often each layer signed it (`n17_seen_cell14.py`, written at 22:08Z, before any table of Part D was gathered; seen worlds; a count and no more):

| Share | Layer | Volumes with a false `SUPPORT` | Rows with a false `SUPPORT` | Parents with one |
|---|---|---|---|---|
| 0.50 | reference (`exp1010` with the routing) | 41 of 2,048 = 0.020 | 82 | 20 of 64 |
| 0.50 | `x11g` | 13 of 2,048 = 0.006 | 26 | 8 of 64 |
| 0.50 | `x13c` | 2 of 2,048 = 0.001 | 3 | 1 of 64 |
| 0.50 | one-ratio shadow | 2 of 2,048 = 0.001 | 3 | 1 of 64 |
| 0.80 | reference (`exp1010` with the routing) | 244 of 2,048 = 0.119 | 675 | 59 of 64 |
| 0.80 | `x11g` | 74 of 2,048 = 0.036 | 155 | 40 of 64 |
| 0.80 | `x13c` | 0 of 2,048 = 0.000 | 0 | 0 of 64 |
| 0.80 | one-ratio shadow | 0 of 2,048 = 0.000 | 0 | 0 of 64 |

A parent holds 32 such volumes at each share, so 64 parents hold 2,048 at a share of 0.50, and each is evaluated six times: two directions and three proposals. `x13c` signed in 2 of them. If false `SUPPORT`s fell on volumes independently at that rate, a fresh draw of 64 parents would come out without one with a chance of 0.135. The rate is two volumes in one parent, so it is known to a factor of several and no better.

One property of the builder bears on that count. `materialize_v2_cell_observations` draws the textures and the noise of a slot once and uses them for all eight volumes of the slot, so the 4,096 volumes of cell 14 in a rehearsal are 512 draws, each seen at eight combinations of share and slope. The two false volumes of `x13c` are in one slot. Part D drew every volume from a stream of its own. For a given rate per volume, false volumes that come in clusters leave a rehearsal clean more often than independent ones do, so the figures of this section, which assume independence, err on the careful side.

The other way round: what rate would make a clean draw likely, and how many volumes without a false `SUPPORT` it takes to show such a rate by counting:

| Set | Volumes at a share of 0.50 | Rate per 100,000 volumes for a chance of 0.9 of no false volume | Volumes with none that show that rate (one-sided 95 %) | Rate per 100,000 volumes for a chance of 0.5 | Volumes with none that show that rate |
|---|---|---|---|---|---|
| 64 parents of Schedule B | 2,048 | 5.1 | 58,232 | 33.8 | 8,852 |
| 24 parents of Schedule B | 768 | 13.7 | 21,837 | 90.2 | 3,320 |

| Volumes with no false `SUPPORT` | One-sided 95 % bound on the rate, per 100,000 volumes |
|---|---|
| 768 | 389.3 |
| 1,536 | 194.8 |
| 2,048 | 146.2 |
| 2,304 | 129.9 |
| 3,072 | 97.5 |
| 4,096 | 73.1 |
| 6,144 | 48.8 |
| 12,288 | 24.4 |
| 24,576 | 12.2 |
| 49,152 | 6.1 |

For nine chances in ten of a clean draw of 64 parents, a guard has to hold oblique structure at a share of 0.50 to 5.1 false volumes in 100,000, about a twentieth of what `x13c` showed, and it takes 58,232 volumes without one to show that by counting. Even odds take 8,852.

Where the volumes sit that a guard is tested on (`n17_parth_basis.py`, written at 23:49Z, after I had seen the first half of Part D; seen worlds):

| Share | Slope, µm per voxel | Volumes | the reference signs | `x11g` signs | `x13c` signs |
|---|---|---|---|---|---|
| 0.50 | 0.5 | 512 | 7 | 1 | 1 |
| 0.50 | 1 | 512 | 9 | 2 | 0 |
| 0.50 | 2 | 512 | 15 | 4 | 1 |
| 0.50 | 3 | 512 | 10 | 6 | 0 |
| 0.80 | 0.5 | 512 | 21 | 1 | 0 |
| 0.80 | 1 | 512 | 105 | 7 | 0 |
| 0.80 | 2 | 512 | 98 | 48 | 0 |
| 0.80 | 3 | 512 | 20 | 18 | 0 |

| Share | Family | Volumes | the reference signs | `x11g` signs | `x13c` signs |
|---|---|---|---|---|---|
| 0.50 | F3 | 512 | 4 | 0 | 0 |
| 0.50 | F4 | 512 | 22 | 10 | 2 |
| 0.50 | F5 | 512 | 0 | 0 | 0 |
| 0.50 | F6 | 512 | 15 | 3 | 0 |
| 0.80 | F3 | 512 | 66 | 16 | 0 |
| 0.80 | F4 | 512 | 88 | 26 | 0 |
| 0.80 | F5 | 512 | 4 | 4 | 0 |
| 0.80 | F6 | 512 | 86 | 28 | 0 |

Two things follow for the design. The volumes the reference signs are many at a share of 0.80 and few at 0.50, while both false volumes of `x13c` are at 0.50: the lag-drop test is weakest where the shared structure is weakest. And the ribbed family adds almost nothing to this cell, so leaving it out of Part D cost little.

### 7.2 What is still open after Part D

Part D measured how often a guard statistic passes, on one geometry, with the right proposal and two surrogates. Three things are open, and each needs something Part D does not have.

1. **The rate of false `SUPPORT`.** It needs the full null, and enough oblique structure to tell a few false volumes in 100,000 from none.
2. **Yield where the rehearsal reads it.** The stop rules read cells 0, 2, 3 and 15. Part D has scenes like cells 0 and 15 at another grid factor, and nothing like the tilted sheets of cells 2 and 3 or the veto of a wrong proposal. Sections 6.7 and 6.8 looked at them on seen rows, which by Decision 40 cannot choose anything.
3. **The form.** In place of the lag test or beside it; asked of the deciding direction or of both.

What the readings of sections 5 and 6 say about each:

1. **The rate.** In neither half could the reference sign an oblique-alone volume in a direction that a primary passes: 0 of 3,072 each time. That bounds the rate at 0.0010 a volume, about twenty times short of what section 7.1 asks. Part D cannot do better at its size, and it was not built to.
2. **The yield.** On the one geometry of Part D the primaries keep 0.880 and 0.905 of the plain shifts the reference could sign on the second half, and 0.958 of the mildly tilted ones (sections 6.2 and 6.8). On the seen rows they miss `S2`, because the drift half refuses about three in four right decisions on tilted sheets and on folds (sections 6.7 and 6.8). I expect a fresh draw of those cells to say the same. The lag test with a light intercept guard beside it meets every stop rule on the seen rows, and a rule that lets a decision stand on either way keeps 0.941 of the right decisions there. Neither has been tried on fresh worlds.
3. **The form.** In place of the lag test the guard of Part D gives back the tilted shifts that the lag test refuses (cells 16 and 19). Beside the lag test it only takes away. Asked of both directions it costs yield on plain shifts and on the seen rows and removes nothing that the one direction had left, so the form of one direction is the one to carry and the other a shadow.

### 7.3 The guard is cheap, so it can be asked first

The committed arm forms its lag test inside the evaluation, and only where `x11g` decides. A statistic of the station lags needs no evaluation at all. That changes what a count on oblique structure costs.

Every candidate arm of section 7.4 abstains wherever neither the light intercept guard nor a primary of Part D passes, whatever the reference would say. So the decisions of such an arm on a volume are known exactly from the station lags of the volume, and from the full arm on those directions in which one of the guards passes. Nothing is approximated: where no guard passes, the arm's verdict is an abstention by construction.

| Measured on this machine | Seconds |
|---|---|
| the station lags of a volume, both directions (Part D) | 2.95 |
| building a volume (Part D) | 0.51 |
| the full arm on a volume of cell 14, six rows with 99 surrogates (Stage 3) | 15.90 |
| building a slot of cell 14: one draw of textures and noise, eight volumes (Stage 3) | 3.03 |
| a slot of oblique structure, guard first | 29.4 |
| the same with the full arm on every volume | 153.9 |

| Guard, whatever the gates of the reference say | Oblique-alone volumes at shares 0.50 to 0.80 in which a direction passes, both halves | one-sided 95 % bound | the same at a share of 0.35 |
|---|---|---|---|
| primary of Part D, all shares | 2 of 4,608 = 0.000 | 0.0014 | 12 of 1,536 = 0.008 |
| primary of Part D, shares 0.50 to 0.80 | 9 of 4,608 = 0.002 | 0.0034 | 22 of 1,536 = 0.014 |
| the light intercept guard | 74 of 4,608 = 0.016 | 0.0195 | 375 of 1,536 = 0.244 |

At the shares of cell 14 the primaries of Part D let a direction of well under one oblique-alone volume in a hundred pass, and the light intercept guard about two in a hundred. So the full arm is needed on few of them: a slot of eight volumes costs 29.4 s with the guards first and 153.9 s with the arm on every row. With that, counting to the size section 7.1 asks for is within reach of this machine:

| For | Slots of oblique structure in it | Chance of no false slot | False slots per 10,000 at most | Slots without one that show it (95 %) | Volumes | Core-hours, guard first | Hours on seven workers | Core-hours with a lean extraction (an estimate) | Core-hours with the full arm on every volume |
|---|---|---|---|---|---|---|---|---|---|
| a rehearsal of 64 parents | 512 | 0.5 | 13.5 | 2,213 | 17,704 | 18.1 | 2.6 | 11.4 | 94.6 |
| a rehearsal of 64 parents | 512 | 0.8 | 4.4 | 6,874 | 54,992 | 56.2 | 8.1 | 35.4 | 293.8 |
| a rehearsal of 64 parents | 512 | 0.9 | 2.1 | 14,558 | 116,464 | 118.9 | 17.2 | 75.1 | 622.2 |
| 24 parents of Schedule B | 192 | 0.5 | 36.0 | 830 | 6,640 | 6.8 | 1.0 | 4.3 | 35.5 |
| 24 parents of Schedule B | 192 | 0.8 | 11.6 | 2,578 | 20,624 | 21.1 | 3.0 | 13.3 | 110.2 |
| 24 parents of Schedule B | 192 | 0.9 | 5.5 | 5,460 | 43,680 | 44.6 | 6.5 | 28.1 | 233.4 |

The lean extraction in the table is an estimate and not a measurement: the station-lag routine of Part D forms 61 correlation peaks for a volume-direction and the two statistics of the primaries use 33 of them. A routine that forms only those would have to be shown equal to the one of Part D, value for value, on seen volumes before it is used.

This order does not work for `x13c` as committed, whose lag test exists only inside the arm. It is compared on the rows where the full arm runs anyway.

### 7.4 The proposal

Fresh worlds under `1069600|10696124`, the hardened builder of Note 016, the committed arm unchanged and called as the rehearsal calls it (99 surrogates, backend `auto` with the `v1011` routing), and the station lags of Part D on every volume in both directions. Every arm below is a verdict column made from those two, so all of them are read on the same rows.

**Arms.**

| Arm | What it is | What it is for |
|---|---|---|
| the reference | `exp1010_psdfb`, as committed | the load, and what a guard retains of it |
| `x11g` | the committed gates with no lag test | the base every guard arm is cut from; its false decisions are what a guard has to refuse |
| `x13c` | as committed | comparison; its lag test exists only inside the arm, so it is read where the full arm runs |
| `g14a` | a decision of `x11g` stands only where the deciding direction passes C14 with the cuts 0.015223 and 0.201766 | the primary of Part D for all shares, which the reading rule of its freeze obliges me to propose |
| `g14b` | the same with the cuts 0.004452 and 0.201766 | the primary of Part D for the shares 0.50 to 0.80 |
| `t14a` | a decision of `x11g` stands where the lag test of the arm passes and the deciding direction passes the light intercept guard (C10 with the cut 0.012713), or where `g14a` lets it stand | the rule with two ways through of section 6.8 |
| `t14b` | the same with `g14b` in place of `g14a` | the same, with the wider primary |
| shadows | `x13c` with the light intercept guard beside it; each guard asked of both directions | recorded on every row; no bar |

The cut-points are those fixed on the first half of Part D. Nothing is fitted again: not on the second half, not on the seen rows, not on Part H. The freeze of Part D asks for a plain statement of what its primaries give up, and it is this: of real shifts that sit on shared oblique structure they keep 0.257 and 0.432 of the scene-directions at a share of 0.50 and 0.001 and 0.081 at a share of 0.80 (section 5.6); and on the second half the second of them lets 16 oblique-alone volumes of 3,072 pass in a direction, 10 of them at a share of 0.35, where the first lets 8, 7 of them at a share of 0.35. The form of `t14a` and `t14b` is another matter. I put it together after the regression check on the seen rows, and I ask in section 10 whether you admit such an arm under Decision 42c.

The candidates are ordered by what they let stand. `g14b` passes wherever `g14a` does, `t14a` wherever `g14a` does, and `t14b` wherever any of the other three does. I do not choose among them here. Part D points both ways between the two primaries (section 6.6), and the seen rows may not choose, though they say plainly what I expect: that `g14a` and `g14b` miss the yield reading on the tilted sheets and the folds, and that `t14a` meets it. One rule fixed before the draw says which arm is judged:

- the first of `g14a`, `g14b`, `t14a` and `t14b` that meets the yield reading on stage Y is the candidate, and stage K judges that arm and no other;
- if none of the four meets it, stage K is not run and the guard goes back;
- if the candidate fails the safety reading, the guard goes back. No second arm is read against the bar on the same blocks.

The order runs from the primaries to the arms with two ways through, so the candidate is the strictest guard that the committed yield rule can live with. Whichever it is, what it lets pass of oblique structure at a share of 0.35 is reported beside it, as the freeze of Part D requires for the second family.

**Stage Y, the yield cells on fresh parents.** The cells the yield rules are read on, with the full arm and the station lags on every row, read by the committed scorer once for each arm:

| Stage Y | Fresh parents | Rows | Volumes | Core-hours of the arm | of the station lags | Core-hours | Hours on seven workers |
|---|---|---|---|---|---|---|---|
| cells 0, 2, 3, 15 | 16 | 1,280 | 512 | 1.4 | 0.4 | 1.8 | 0.3 |
| cells 0, 2, 3, 15 | 32 | 2,560 | 1,024 | 2.7 | 0.8 | 3.6 | 0.5 |
| cells 0, 2, 3, 15 | 64 | 5,120 | 2,048 | 5.4 | 1.7 | 7.1 | 1.0 |
| the same and cells 4, 5, 16, 19 | 16 | 5,888 | 1,792 | 5.1 | 1.5 | 6.6 | 1.0 |
| the same and cells 4, 5, 16, 19 | 32 | 11,776 | 3,584 | 10.2 | 2.9 | 13.1 | 1.9 |
| the same and cells 4, 5, 16, 19 | 64 | 23,552 | 7,168 | 20.3 | 5.9 | 26.2 | 3.8 |

| Cell | Rows in a parent | Volumes in a parent | Seconds of the arm | Seconds of the station lags |
|---|---|---|---|---|
| 0 | 16 | 8 | 67 | 24 |
| 2 | 16 | 8 | 56 | 24 |
| 3 | 16 | 8 | 58 | 24 |
| 15 | 32 | 8 | 125 | 24 |
| 4 | 16 | 8 | 66 | 24 |
| 5 | 16 | 8 | 69 | 24 |
| 16 | 128 | 32 | 222 | 95 |
| 19 | 128 | 32 | 479 | 95 |
| 14 | 384 | 64 | 1018 | 189 |

Cells 16 and 19 are where the committed lag test costs most (it refuses every right decision of `x11g` on cell 16, section 6.7), and cells 2 to 5 are where the guard of Part D does. Stage Y is therefore more than a gate before stage K. It is the first fresh look at the finding of section 6.7, and it leaves the station lags of fresh tilted sheets and folds on disk, which is what a repair of the drift half would be worked out on. If you want one thing run before anything else is decided, it is stage Y.

**Stage K, oblique structure in bulk, the guards first.** Oblique shared structure alone as cell 14 of Schedule B holds it: slots of eight volumes from one draw of textures and noise (shares 0.50 and 0.80, slopes 0.5 to 3 µm per voxel along the chart), over the four families, the two pitches, both noise models and both lattice positions. The scene code of Part D composes them; its self-test showed that it gives the builder's volumes digest for digest on the seen scenes tried. The count is in slots and not in volumes, because the slots of a rehearsal are independent draws by construction and the volumes of a slot are not: a rehearsal of 64 parents is 512 slots, and it is clean when none of them holds a false `SUPPORT`. Stage K runs in blocks of 1,024 slots, two rehearsals' worth. What a count shows:

| Blocks of 1,024 slots | Slots | Volumes | False slots found | Per 10,000 slots: point | one-sided 95 % bound | Chance of a clean rehearsal at the point rate | at the bound | Chance of 24 clean parents at the bound | Core-hours, guard first |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,024 | 8,192 | 0 | 0.0 | 29.2 | 1.00 | 0.22 | 0.57 | 8.4 |
| 1 | 1,024 | 8,192 | 1 | 9.8 | 46.2 | 0.61 | 0.09 | 0.41 |  |
| 1 | 1,024 | 8,192 | 2 | 19.5 | 61.4 | 0.37 | 0.04 | 0.31 |  |
| 2 | 2,048 | 16,384 | 0 | 0.0 | 14.6 | 1.00 | 0.47 | 0.76 | 16.7 |
| 2 | 2,048 | 16,384 | 1 | 4.9 | 23.1 | 0.78 | 0.31 | 0.64 |  |
| 2 | 2,048 | 16,384 | 2 | 9.8 | 30.7 | 0.61 | 0.21 | 0.55 |  |
| 4 | 4,096 | 32,768 | 0 | 0.0 | 7.3 | 1.00 | 0.69 | 0.87 | 33.5 |
| 4 | 4,096 | 32,768 | 1 | 2.4 | 11.6 | 0.88 | 0.55 | 0.80 |  |
| 4 | 4,096 | 32,768 | 2 | 4.9 | 15.4 | 0.78 | 0.46 | 0.74 |  |
| 7 | 7,168 | 57,344 | 0 | 0.0 | 4.2 | 1.00 | 0.81 | 0.92 | 58.6 |
| 7 | 7,168 | 57,344 | 1 | 1.4 | 6.6 | 0.93 | 0.71 | 0.88 |  |
| 7 | 7,168 | 57,344 | 2 | 2.8 | 8.8 | 0.87 | 0.64 | 0.84 |  |
| 14 | 14,336 | 114,688 | 0 | 0.0 | 2.1 | 1.00 | 0.90 | 0.96 | 117.1 |
| 14 | 14,336 | 114,688 | 1 | 0.7 | 3.3 | 0.96 | 0.84 | 0.94 |  |
| 14 | 14,336 | 114,688 | 2 | 1.4 | 4.4 | 0.93 | 0.80 | 0.92 |  |

A side stratum of one block at the shares 0.35 and 0.65, with the drift also across the chart, keeps the scope of Decision 42a in view. For `t14a` and `t14b` it is more than a formality: at a share of 0.35 Part D leads me to expect about 7 oblique-alone volumes in 1,000 that the reference could sign in a direction they let through (section 6.8), and the null will not refuse all of those. I report the stratum with no bar, and I ask in section 10 whether a share of 0.35 belongs under the bar.

**How it would be read.** Fixed in the freeze of Part H, before its first draw:

1. **Yield, on stage Y.** The committed scorer reads `S2`, `S2b`, `S2c` and `S4` on the fresh parents with the arm as the candidate column and the committed floors, the correlated sub-floor of 0.15 included (Decision 44). An arm meets the yield reading when all four pass.
2. **Safety, on stage K.** A slot is false for an arm when the arm gives a false `SUPPORT` on any of its 48 rows (eight volumes, two directions, three proposals). The candidate meets the safety reading with no false slot in the planned number of blocks. It fails at its second false slot. With exactly one, the reading is "not shown": the rate and its bound are reported, and whether that is enough for a rehearsal is your decision and not mine.
3. **No false decision anywhere else.** A guard arm only removes decisions of `x11g`, so outside oblique structure it cannot hold a false decision that `x11g` does not hold. The false decisions of every arm on the cells of stage Y are counted all the same, and one of them fails the arm.
4. **Order and early stop.** The self-test first, then stage Y, then the calibration stratum, then stage K block by block. Stage K is read after every block and ends when the candidate has failed.
5. **Predictions** for every reading are written into the freeze before the first draw.

Reported with no bar: the calibration stratum, the shadows, the side stratum, the arms that are not the candidate, cells 4, 5, 16 and 19, and `x13c` wherever the full arm ran.

**The calibration stratum.** In the first 256 slots of stage K the full arm runs on every row. That gives the count a denominator: how many volumes the reference and `x11g` sign falsely on these fresh worlds, and how many of them each guard refuses. At the rates of the seen rows the stratum would hold about this many:

| A stratum of 256 slots (2,048 volumes) with the full arm on every row: 10.9 core-hours | Volumes of cell 14 with a false `SUPPORT` in the seen rows of Stage 3 | Expected in the stratum at that rate |
|---|---|---|
| the reference | 285 of 4,096 | 142.5 |
| `x11g` | 87 of 4,096 | 43.5 |
| `x13c` | 2 of 4,096 | 1.0 |

It also checks the shortcut: the verdicts of the guard arms computed with the guards first have to equal, row for row, those computed from the full arm on every row. And it shows `x13c` on the same worlds, though one expected false volume says little about its rate.

**What a count of this kind can and cannot show.** A clean count bounds the rate from above; it certifies a guard only if the guard is much better than it needs to be. The table gives, for a true rate named by the chance it leaves of a clean rehearsal, how stage K would come out:

| A true rate that leaves a rehearsal clean with chance | False slots per 10,000 | Blocks | Slots | False slots expected | Chance of none | of exactly one | of two or more |
|---|---|---|---|---|---|---|---|
| 0.50 | 13.53 | 4 | 4,096 | 5.54 | 0.00 | 0.02 | 0.97 |
| 0.50 | 13.53 | 7 | 7,168 | 9.70 | 0.00 | 0.00 | 1.00 |
| 0.50 | 13.53 | 14 | 14,336 | 19.39 | 0.00 | 0.00 | 1.00 |
| 0.80 | 4.36 | 4 | 4,096 | 1.78 | 0.17 | 0.30 | 0.53 |
| 0.80 | 4.36 | 7 | 7,168 | 3.12 | 0.04 | 0.14 | 0.82 |
| 0.80 | 4.36 | 14 | 14,336 | 6.25 | 0.00 | 0.01 | 0.99 |
| 0.90 | 2.06 | 4 | 4,096 | 0.84 | 0.43 | 0.36 | 0.21 |
| 0.90 | 2.06 | 7 | 7,168 | 1.47 | 0.23 | 0.34 | 0.43 |
| 0.90 | 2.06 | 14 | 14,336 | 2.95 | 0.05 | 0.15 | 0.79 |
| 0.95 | 1.00 | 4 | 4,096 | 0.41 | 0.66 | 0.27 | 0.06 |
| 0.95 | 1.00 | 7 | 7,168 | 0.72 | 0.49 | 0.35 | 0.16 |
| 0.95 | 1.00 | 14 | 14,336 | 1.44 | 0.24 | 0.34 | 0.42 |
| 0.99 | 0.20 | 4 | 4,096 | 0.08 | 0.92 | 0.07 | 0.00 |
| 0.99 | 0.20 | 7 | 7,168 | 0.14 | 0.87 | 0.12 | 0.01 |
| 0.99 | 0.20 | 14 | 14,336 | 0.28 | 0.75 | 0.21 | 0.03 |

With seven blocks, a guard that would fail every second rehearsal is stopped almost surely, and one that would fail one rehearsal in five is stopped four times in five. A guard good for 99 rehearsals in 100 passes with a chance of 0.87. A guard that is just good enough, nine in ten, passes cleanly only about one time in four. So a clean stage K is strong evidence, and a single false slot is not proof of a bad guard. That is why the reading has a middle outcome that is handed to you.

**What it would cost.**

| Blocks of stage K | Slots of stage K | Core-hours: stage Y on 64 parents | the calibration stratum | the rest of stage K, guard first | Core-hours in all | Hours on seven workers | Chance of a clean rehearsal at the 95 % bound: no false slot | one false slot |
|---|---|---|---|---|---|---|---|---|
| 4 | 4,096 | 26.2 | 10.9 | 31.4 | 68.5 | 9.9 | 0.69 | 0.55 |
| 7 | 7,168 | 26.2 | 10.9 | 56.5 | 93.6 | 13.5 | 0.81 | 0.71 |
| 14 | 14,336 | 26.2 | 10.9 | 115.0 | 152.1 | 22.0 | 0.90 | 0.84 |

These are core-hours of this machine from measured seconds (section 7.3), with the guards first and the station-lag routine of Part D as it is. The side stratum is one block more and is not in the totals of the table. It costs 13.0 core-hours, more than a block of stage K, because at a share of 0.35 the light intercept guard passes in a quarter of the volumes and the full arm has to run on those. The hours assume seven workers that deliver what they delivered in Part D (6.91 workers' worth); the machine is shared, so they are estimates. There is no GPU path for this code.

I recommend seven blocks. A clean count then leaves a rehearsal clean with a chance of at least 0.81 at the 95 % bound, and the validation set of 24 parents with more. Four blocks would save about a quarter of the time and leave that figure at 0.69. Fourteen blocks reach 0.90 for 152 core-hours. The size is yours to set (section 10, item 49): it is the answer to how sure a clean draw has to be.

A leaner station-lag routine would cut stage K by about two fifths (section 7.3). I would write it only if you want the larger size, and show it equal to the routine of Part D value for value before it is used.

**The other course.** The proposal above tests what there is. The other course is to repair the drift half first, so that one guard is shut at a share of 0.35 and also keeps the tilted sheets and the folds, and to hold the head-to-head until then. It costs a round. Its first step would be the same stage Y, read for the station lags of the tilted and the pinched cells and not for a bar, together with oblique structure laid on those two geometries, which no world holds today. I set the two courses side by side in section 10, item 47.

### 7.5 What Part H cannot show

- **Oblique structure on tilted or pinched sheets.** Neither Schedule B nor Part D holds it, and stage K as proposed does not either. On such sheets the arms with two ways through rest on the lag test and the light intercept guard, because the guard of Part D mostly refuses there. What those two let through when the shared structure is oblique and the sheets are tilted is not known. The helper of Note 016 takes a geometry argument for a shift on oblique structure, and I have used it on the parallel geometry only. Oblique structure alone on another geometry is in neither the builder nor my scene code.
- **Sheets whose own texture changes with depth.** The second condition of the guard compares the drift across the sheets with the drift inside a side. In every world of the builder a side keeps its own texture over the 3.75 voxels of the envelope (the coherence inside a side is about 0.9, section 5.8). If a real sheet loses its own texture faster than that, the drift inside a side is measured on less, and I do not know what the condition does then. No synthetic world I have can say, and the Real-CT holds are in force. A cell of the builder whose sheets decorrelate with depth would be the place to find out before any attribution rests on this guard.
- **Shifts much shorter than those built.** The first condition asks for evidence of a lag at zero separation, and that evidence grows with the lag. Schedule B has 12, 15 and 18 µm. Stage Y reads the yield at each; below 12 µm nothing is built.
- **The covariance of Stage 6.** Part H runs on the covariance as committed. The audit says that under a covariance that is right the reference signs about 1.8 times as many false `SUPPORT`s on cell 14 of its sample (4.7), so a change there is a change of the load on the guard, and belongs in a freeze of its own after the guard is settled. When I wrote the expectations of the audit's second re-run I meant to propose that covariance as a second arm of Part H. I have left it out: it would about double the evaluations wherever a guard passes, and it answers a question that arises only once the covariance is changed. If you want the margin known earlier, it can be a shadow column of stage K that decides nothing.
- **A rehearsal.** Part H is on the audit root. By Decision 40 the guard it leaves standing still has to pass a full rehearsal of 64 parents on `1069700|10697006`.

## 8. Cost

All of it `0.00 CU`, on the local CPU. No part of this code has a GPU path.

| Item | What ran | Core-hours | Hours of wall time |
|---|---|---|---|
| 2 | the counterfactual run of the audit: 98 units, 8,352 observations, 6 workers | 9.74 | 1.65 |
| 2 | the same units under the law of the noise: 98 units, 8,352 observations, 6 workers | 9.34 | 1.58 |
| 3 | the rehearsal before the freeze: 172 scene-directions, one process | 0.10 | 0.10 |
| 3 | Part D: 192 units, 33,024 scene-directions, 7 workers | 33.15 | 4.79 |
| section 6.7 | the seen rows of Stage 3 rebuilt for the regression check: 2,242 slots, 6,736 volume-directions, station lags only | 2.98 | 0.51 |

The freeze estimated 23.5 to 33.0 core-hours for Part D. The run took 33.15. See item 1 of the next section.

## 9. What I got wrong, and what my own work could not see

1. **Of my two cost figures for Part D only the upper one held.** The freeze gave 23.5 to 33.0 core-hours. The lower figure came from a rehearsal with one process running. The upper rested on 3.6 seconds a scene-direction, measured earlier with six other processes busy. With seven workers on this eight-core machine a scene-direction took 3.61 seconds, so the run needed 33.15 core-hours and 4.79 hours of wall time, where I had written "about 4.7 hours". Nothing was cut short. For Part H I use the measured figures, and I give one figure with its assumption and not a range whose lower end I do not believe.
2. **The tables of the audit name an earlier state of its script.** `n17_d43_tables.json` was written by the `tables` part of `n17_d43_audit.py` at 18:39Z, when the `validate` and `run` parts of the same file were not finished. I went on writing in that file, so the digest the tables record (`246990bb724f`) is not the digest on disk (`ec07ef303d50`). I did not write the tables again, because their time stamp is the evidence that they were read after the expectations. The manifest writer runs the `tables` part of the script on disk again in memory and compares: every field but the script digest and the time is equal. A part whose output is evidence of an order belongs in a file of its own; I will keep it so.
3. **Two expectations of the audit failed**, X6 in part (a) and X9 (4.4 and 4.6). In both I had the first mechanism right and missed that the evaluator's estimated lateral length already carries the interpolation of a half-way chart.
4. **How much the predictions of Part D are worth.** They were written with seen worlds in view: the previews, the rehearsal and a dry run of the reading code on the rehearsal rows. I revised several of their intervals on that evidence before the freeze, and added four candidates and one statistic. The freeze says so. A prediction that held is therefore weaker evidence for the theory behind it than its wording suggests. No cut-point came from a seen world.
5. **The preview before the freeze held one regression slot at the wrong pitch.** Its comment says that its last two slots are the slot of the false `SUPPORT`s and the slot of the near-misses of Note 015. For parent 4 it took the pitch of 9.362 µm, and the near-misses are at 8.640 µm. It also left out the slope of 0.5 µm per voxel, so observation 29 of parent 43 was not in it. I found both while preparing the regression check of section 6.7, which uses the right slots. What it means for the freeze: of the five regression rows of Decision 40, the candidates were drawn up with the statistics of one volume in view (observations 40 and 41 of parent 43) and not of three.
6. **The plan of the regression check was written twice.** The first plan, at 00:25Z, named a script whose reading part was not finished. I finished it, tested it on made-up statistics (no statistic of a seen row was formed for the test), and wrote the plan again at 00:30Z, before any unit existed. The second plan names the first and records that the operating points and the expectations are the same in both.
7. **The predictions of the two addenda were tuned on the first half.** That is what they are for, but the tuning went further than I would like: I wrote first drafts before I had run the addenda's code on the rows of the first half, a dry run on those rows showed several drafts failing there or resting on too little, and I rewrote them before each plan was fixed. The plans hold the final wording only. A prediction of an addendum that held says that the second half is like the first; it is no evidence for the reasoning I attached to it.
8. **Slips in my tabulation scripts, found before their results were used.** `n17_seen_ratios.py` at first counted every decision that was not right as false, which put the `CONTRADICT`s of a `NO_CORRESPONDENCE` row among the false decisions; `n17_seen_pairs.py` named a column of the committed rows wrongly and stopped. Both were corrected before the files in this folder were written.
9. **Three of the five expectations of the regression check failed, and the reason was mine to find earlier.** I expected the primary of all shares to keep at least 0.80 of the right decisions of `x11g` (it keeps 0.741), either primary to meet the floor of `S2` (neither does), and the form `guard2` to keep at least 0.95 of what the form of one direction keeps (0.916). The plan says that I did not know what the statistics do on tilted sheets and on folds, and I gave the first two three chances in five all the same. The fault lies further back, in the design of Part D: I chose one geometry for it, and the cut of the drift half was anchored on real shifts of that geometry alone. Had the real shifts of Part D included sheets like those of cells 2 to 5, the freeze would have shown the cost on fresh worlds, and the regression check would not have had to find it on seen ones.
10. **Section 6.8 was designed after everything else had been read.** The split of the guard into its two halves by cell, the rule with two ways through, and the comparison of the two cell 9 slots (`n17_followup.py`, `n17_seen_guard_cell9.py`) were written after the regression check and after every row of Part D. Their cuts were fixed on the first half of Part D. The form of the rule with two ways through was prompted by seen rows; section 10 asks whether it may be an arm.
11. **Two expectations of the audit's second re-run failed, and I no longer want the run for what I wrote it for.** Y2 and Y4 assumed that the covariance enters the reference at Stage 6 and nowhere else. It also sets the admissible widths of the profile (4.7). That is in the code a few lines below the profile statistics, and I could have read it before I wrote them. The expectations file also calls the run a stress arm that I propose for Part H. After the regression check I do not propose it (7.5).
12. **The tabulation that explains those two failures is post hoc, and I wrote it three times.** `n17_d43_oracle_width.py` was written after the reading of the second re-run, with nothing written down before it. Its first form compared the counterfactual with the law of the noise for the reference alone. Seeing its result, I added the count of Y4, and then the comparison with the covariance as committed. The file in this folder is the last form, and the finding I lean on most, that the committed set of admissible widths is too narrow, comes from the part I added last.
13. **The arithmetic of the proposal was changed after the regression check.** `n17_parth_proposal.py` first counted the full arm only where a primary of Part D passes. The arms with two ways through need it wherever the light intercept guard passes as well, which raised the cost of a slot of stage K by about a tenth. The file in this folder is the later state.
14. **I did not look at `origin/main` while I worked.** The sync gate ran at 18:15Z, and the first of four later commits is dated nine minutes after it. Two of them hold a Co-Scientist return on the two questions of this note, and Note 018. Had I fetched before I wrote the proposal of section 7, it would have been written with them in view. Section 12 is what I can say after a first reading. It is no audit of the return.

What my own work could not see:

- **Part D is statistics only.** It measures how often a guard statistic passes. A false `SUPPORT` also needs the reference to sign. Part D sees which rows passed every gate before the null, which is as close as two surrogates come, and nothing of the null itself.
- **One geometry.** Planar sheets 2.5 voxels apart with chart B on the coarser grid; three families, without the ribbed one; shifts of 15 and 18 µm; shares and slopes on a grid; every proposal for a real shift is the right one. A fold, a pinch, a tilted sheet or a wrong proposal is not in it. The regression check of section 6.7 has them, on seen worlds only, and it is on them that the guard of Part D loses its yield.
- **No world holds oblique structure on tilted or pinched sheets.** Schedule B does not, and Part D does not. Nothing in this note says what any guard lets through there.
- **One depth envelope.** The builder gives a side one texture through its depth. Every statistic of Part D that looks inside a side was measured in that regime and in no other (section 12, point 7).
- **The two halves are replicates of one design.** Reading the second half with the cuts of the first measures the chance in taking a cut from 3,072 volumes. It is not a confirmation on another kind of world.
- **The audit ran on 16 seen parents.** Its two re-runs say what those covariances would have done on worlds already seen. They are no safety result for any evaluator.
- **`external/villa/` is not in my checkout**, so I could not read `SCROLL_ANATOMY.md`. The outward envelope of 3.75 voxels is taken from Note 016 as given.

## 10. Decisions I am asking for

Numbered on from 45.

46. **The reading of Part D.** By the rules of its freeze Part D gives a usable frontier in both families and a clean rule in neither. So Part H is proposed and not run (Option A of Decision 45), and `1069600|10696123` is spent. I ask you to confirm that reading.
47. **Which course.** Two are open in section 7.4, and Note 018 names a third.
    - (a) **Part H as proposed**, on `1069600|10696124`, from the review folder: the committed arm unchanged, the station lags of Part D beside it, every arm a verdict column on the same rows; stage Y first, then the candidate that the yield reading leaves, on stage K. This needs your ruling on the arms with two ways through. Their cuts are those of the first half of Part D, but I put their form together after the regression check on seen rows, and Decision 42c speaks of limits and cut-points.
    - (b) **Repair first.** The drift half of the guard is repaired for sheets that are tilted or pinched, on fresh worlds that hold such sheets with and without oblique structure, and the head-to-head waits for it.
    - (c) **Arms from the Co-Scientist return** that Note 018 names: `M3`, and `M4` with equal envelopes. This note has not measured them. Section 12 says why I ask that each of them is first asked on the seen rows of Stage 3, and what the return says of tilted shifts.

    I recommend that the freeze of Part H is written as section 7.4 has it and that stage Y is run and read before anything else. Stage Y is the first step of both courses and costs the same in either (26.2 core-hours). If a primary of Part D is the candidate after it, stage K follows. If the candidate is `t14a` or `t14b`, I come back with the reading of stage Y, and the choice between stage K and the repair is yours with fresh numbers in hand.
48. **A share of 0.35.** Decision 42a names it. On what Part D can show, the primaries are shut there: none of 1,536 oblique-alone volumes that the reference could sign in a passing direction. The lag test is not (20 of 1,536), and the arms with two ways through keep about half of that (11 of 1,536). Cell 14 of Schedule B holds no share below 0.50, so `S1` cannot see any of this. I ask whether a share of 0.35 is inside what a guard has to hold. If it is, `t14a` and `t14b` are stopgaps, course (b) is the one that leads somewhere, and cell 14 needs that share before a clean rehearsal means what it should.
49. **How sure a clean draw has to be.** Decision 44 left the power of a single draw to be looked at again after Round 10.12, for the yield sub-floor. The same question stands for `S1`, and it sets the size of stage K: what chance of a clean rehearsal do you want shown before `1069700|10697006` is drawn, and what chance of a clean screen before `1070000` is? Section 7.4 has the table. I recommend seven blocks: 93.6 core-hours with stage Y and the calibration stratum, about 13.5 hours on seven workers, for a chance of at least 0.81 at the bound after a clean count. The side stratum at the shares 0.35 and 0.65 is 13.0 core-hours more.
50. **Where the guard is written.** If Part H leaves a guard standing, it has to become a layer of the arm in `src/` before the rehearsal, and that file is yours. I propose that Part H runs from the review folder first and that the layer is written afterwards and checked against the rows of Part H value for value, so that the rehearsal runs on code whose statistics are already on record. I audit it as I audited `round10_11_candidate_arm.py`.
51. **The covariance of Stage 6 (Decision 43).** The audit confirms your reading of the code and your caution about the load: under a covariance that is right the reference signs about 1.8 times as many false `SUPPORT`s on cell 14 of the sample. I recommend that the covariance stays as committed while the guard is repaired, and that a corrected covariance is a later change with a freeze of its own, a new reference column and a fresh rehearsal. Two things belong in that change beside the function itself: the four sibling places where the same product stands, and the tolerance of the admissible widths of the profile, because the covariance sets that set as well and as committed it is too narrow (4.7, post hoc). Whether stage K of Part H carries the reference under the law of the noise as a shadow column is yours to say (7.5); I have left it out. Note 018 plans the exact covariance of the Co-Scientist return inside the arm for Part H. If you put it there, I ask that Part H carries both covariances as columns of every row (section 12).
52. **Worlds that are missing.** Three kinds, and the builder is yours.
    - Oblique shared structure on the tilted and the pinched geometry. Either course of item 47 needs it: course (b) to repair the drift half, course (a) to know what the lag test and the light intercept guard let through where the guard of Part D is blind (section 7.5).
    - A cell in which a side loses its own texture over the envelope, before any Real-CT attribution rests on a guard that compares the drift across the sheets with the drift inside a side. I cannot build it in the review folder without a model of how a real sheet decorrelates, and `SCROLL_ANATOMY.md` is not in my checkout.
    - A share of 0.35 in cell 14, if item 48 is answered with yes.
53. **The lag-drop ratio.** Whether the committed lag test stays in the arm. Alone it is not safe enough: in Part D the reference could sign 14 and 10 oblique-alone volumes of 3,072 in a direction it passes, and it is the layer that failed Stage 3b. It refuses every right decision on cell 16 and a third of them on cell 19. A ratio far below zero is no signature of oblique structure (sections 5.8 and 6.1), so I see no case for a two-sided rule. But it is the only guard on the table that keeps the tilted sheets and the folds. I recommend that it stays, as one of the two ways of `t14a` and as a shadow on every row, and that nothing rests on it alone.

## 11. Files

Everything is in `reports/round10_10_gaal_review/round10_12_note017/`. `note017_manifest.json` lists every file with its digest and role and holds the checks made when it was written.

| Item | Files |
|---|---|
| 1 | `n17_sync_gate.py`, `n17_sync_gate.json` |
| 2, before looking | `n17_d43_expectations.py`, `n17_d43_expectations.json` |
| 2, the audit | `n17_d43_audit.py` (parts `tables`, `validate`, `run`, `analyse`), `n17_d43_tables.json`, `n17_d43_validate.json`, `n17_d43_run_ledger.json`, `n17_d43_run.log` |
| 2, rows | `n17_d43_rows.csv` (every layer on 8,352 observations under the counterfactual), `n17_d43_stage6.csv` (every main call under three covariances), with a schema file each |
| 2, the reading | `n17_d43_analyse.py`, `n17_d43_analysis.json` |
| 2, the second re-run | `n17_d43_oracle_expectations.py`, `n17_d43_oracle_expectations.json`, `n17_d43_oracle_run_ledger.json`, `n17_d43_oracle_run.log`, `n17_d43_oracle_rows.csv` and `n17_d43_oracle_stage6.csv` with a schema file each, `n17_d43_oracle_analyse.py`, `n17_d43_oracle_analysis.json` |
| 2, after the second re-run, post hoc | `n17_d43_oracle_width.py`, `n17_d43_oracle_width.json` |
| 3, before the freeze | `n17_partd.py` (parts `selftest`, `preview`, `rehearsal`, `freeze`, `run`, `tables`), `n17_partd_derive.py`, `n17_partd_selftest.json`, `n17_partd_seen_preview.json`, `n17_partd_rehearsal.json` |
| 3, the freeze | `n17_partd_freeze.py`, `n17_partd_freeze.json` |
| 3, the run | `n17_partd_run.log`, `n17_partd_runlog.py`, `n17_partd_runlog.json`, `n17_partd_run_ledger_H1.json`, `n17_partd_run_ledger_H2.json` |
| 3, rows | `n17_partd_rows_H1_centres.csv`, `n17_partd_rows_H1_halfway.csv`, `n17_partd_rows_H2_centres.csv`, `n17_partd_rows_H2_halfway.csv` (8,256 scene-directions each), with a schema file each |
| 3, the cuts | `n17_partd_select.py`, `n17_partd_selected.json` |
| 3, the reading | `n17_partd_analyse.py`, `n17_partd_analysis.json` |
| Outside the freeze, planned before any table | `n17_partd_posthoc.py`, `n17_partd_posthoc_plan.json`, `n17_partd_posthoc.json` |
| Outside the freeze, fixed between the halves | `n17_partd_addendum.py`, `n17_partd_addendum_plan.json`, `n17_partd_addendum.json`, `n17_partd_addendum2.py`, `n17_partd_addendum2_plan.json`, `n17_partd_addendum2.json`, `n17_partd_kinds.py`, `n17_partd_kinds_plan.json`, `n17_partd_kinds.json` |
| Seen rows of Stage 3, tabulated | `n17_seen_ratios.py`, `n17_seen_ratios.json`, `n17_seen_cell14.py`, `n17_seen_cell14.json`, `n17_seen_pairs.py`, `n17_seen_pairs.json`, `n17_parth_basis.py`, `n17_parth_basis.json`, `n17_seen_rules_bothdir.py`, `n17_seen_rules_bothdir.json` |
| Seen rows of Stage 3, replayed with the statistics of Part D | `n17_seen_guard.py` (parts `drytest`, `plan`, `run`, `analyse`), `n17_seen_guard_plan.json`, `n17_seen_guard_run.log`, `n17_seen_guard_run_ledger.json`, `n17_seen_guard_stats.csv` with its schema file, `n17_seen_guard.json`, `n17_seen_guard_cell9.py`, `n17_seen_guard_cell9.json` |
| After the regression check, post hoc | `n17_followup.py`, `n17_followup.json` |
| The Part H proposal, arithmetic | `n17_parth_proposal.py`, `n17_parth_proposal.json` |
| The note | `NOTE017_RESULTS.md` (every table), `note017_template.md`, `note017_index_template.md`, `note017_paste_template.txt`, `note017_build.py`, `write_note017_results.py`, `write_note017_manifest.py`, `note017_manifest.json` |

## 12. Read after the note was written: Note 018 and the four commits behind it

When sections 1 to 11 were finished I looked at `origin/main` before asking to commit, and found it four commits ahead of the commit this work was made on. They add 50 files and change none: a probe of public Real-CT cubes, a Co-Scientist return on the two questions of this note, your intake audit of it, and Note 018, which is addressed to Ada and copies me.

- **Sections 1 to 11 were written without any of it.** No number, design choice or sentence there comes from those commits, apart from the sentences that point here.
- **This section is a first reading and no audit.** I read Note 018 and the commission in full, the summary of the return, and the report of your intake audit. Of the return's report I read parts of its opening summary, sections 2.1, 2.3 and 3.3, and the rows of Table 4 on tilted shifts. Of the probe I read section 4 of its summary, and of the code the lines of five scripts that I cite below. I ran none of that code and checked none of its numbers.
- **The checkout.** The sync gate, every run and the manifest were made on a checkout at `8189ba6fc589d80d437540f06754bd565e41c31a`. Before the commit I fast-forward my branch to `origin/main`, so that `main` can fast-forward over it as Note 018 intends. `git diff --name-status` between the two commits lists additions only, so no file that this work read has changed.
- **The index.** Note 018 leaves the index to this branch. My lines index Note 017 alone.

What follows is where the two bodies of work touch. Each point says what is mine and measured, and what is theirs and only read.

1. **The coupling of covariance and guard has the other sign in the committed evaluator.** Table 5 of the return says that the exact covariance takes the false `SUPPORT`s of a profile-only gate from 100.0 % to 0.0 % at the lattice half way, `A_to_B`, and section 3.1 of Note 018 repeats the figure. The script behind it supposes a gate that signs when `gof_even_joint` is above 12 and above 1.25 times `gof_odd_joint` (`run_wave2_problem_a.py`, lines 523 to 526). With the exact covariance that gate signs none of the plain real shifts either, which is the last row of the same table. The committed evaluator does the opposite. It withholds when a profile statistic is above its limit (`round10_10_registration.py`, lines 793 and 794, and 811 to 834). So a covariance that is too small makes the committed reference refuse too much, and a right one lets more through, false decisions included. The audit measured that on seen worlds: the reference's false `SUPPORT`s on cell 14 of the sample go from 165 as committed to 296 with the exact propagation under the code's own noise model, and to 299 under the law of the noise (4.5 and 4.7). It is what your Decision 43 warned of. For the evaluator as committed, the exact covariance raises the load on the guard, and the return's table does not bear on it.
2. **Two derivations of the missing term agree, and the committed code is not where either puts it.** The return derives the term in closed form: for one sheet at the lattice half way under white noise the true variance is 3.50 times the product, and 3.44 times on a patch of 64 by 64. The model I wrote down before the audit gives 3.45 and 3.47 at the two pitches for the even field at the lattice half way, `A_to_B`, if the lateral length were zero (`n17_d43_expectations.json`). The set-ups differ, one sheet there and the even field of two charts on unequal grids here, and the finite-patch figure and mine are within one percent of each other. In the committed code the lateral length is not zero there. In white-noise worlds the evaluator estimates a lateral correlation length of about half a voxel at the lattice half way, its multiplier switches on, and the measured deficit is 2.00 (4.3). The return's legacy formula takes its multiplier from the noise model it is given, which is the true one (`problem_b_cov.py`, lines 365 to 386), so under white noise it never switches on. Two things follow. The return's figures for the legacy formula belong to a formula that is not quite the committed one. And the 3.5 of the return is a ratio of variances at one lattice position, while the 3.5 of Note 016 is a ratio of counts between combinations (283 signed rows of cell 14 against 79). They are different quantities that happen to be near each other.
3. **The operator is exact when the law of the noise is given, and the evaluator has to estimate it.** The return checks its operator against noise whose kernel it knows, and leaves the estimate on real data to a prediction (its P2: from background patches off the sheet). The counterfactual of the audit is the same quantity by definition, the covariance of the smoothed, trilinearly sampled fields, computed with the evaluator's own estimate of the noise. With that estimate it is still miscalibrated. On noise alone the even statistic, which is 1 when calibrated, has a median of 0.57 at the lattice half way under white noise, because the estimator has read the chart's interpolation as correlated noise and the exact propagation then counts the interpolation a second time. Under correlated noise it has medians of 1.16 to 1.58, because the evaluator's model is a separable exponential and the noise of the builder is not (4.4). So the operator has to come with an estimate of the noise that does not read interpolation as correlation and that fits the noise there is, or it trades one miscalibration for another. I have not run the return's operator. Comparing it with the matrices of the audit on one seen unit is a small step, and I think it is the first one.
4. **Two further places the covariance reaches** are in this note and not in the return: the set of admissible profile widths, whose tolerance does not move with the covariance (4.7, post hoc), and the four sibling functions that hold the same product (4.8).
5. **Every scene of the return has parallel sheets.** Its generator puts both charts on one curvature function at a constant separation, planar or curved (`synthetic_gen.py`, lines 197 to 232), and the script of your intake audit mirrors that generator on planar sheets with other depth envelopes (`scripts/verify_coscientist_round10_12_return.py`). Part D had the same blind spot, and section 6.7 shows what it cost: a guard that passed everything Part D could set keeps 331 of the 1,401 right decisions on the tilted sheets and the folds of cells 2 to 5, where the committed lag test keeps 1,223. On those cells the lag across the sheets gains 0.35 to 0.50 µm per voxel of separation in the median although nothing in the scene drifts (6.8). The operators of the return take a phase that ramps with depth, which is a lag that grows with separation, as the mark of oblique structure, and they have not met such a scene. I do not know what they do there. The replay of 6.7 rebuilt the 2,242 deciding slots of the seen rows in 2.98 core-hours, and any guard that is computed from the station fields can be asked there; an arm's own arithmetic comes on top.
6. **Tilted shifts: the return gives them up from 1 µm per voxel, and Part D kept them.** The tilted scenario of the return is a texture that moves with depth on parallel sheets (`synthetic_gen.py`, lines 433 to 440), which is cell 16 and cell 19 of the schedule. The return lists such a correspondence, at 1 µm per voxel and more, among the regimes in which a CT-only test must abstain, and its Table 4 has `M4` keeping 28.0 % of tilted shifts at 0.5 µm per voxel and 0.0 to 1.5 % from 1 µm on. Its reason is an equivalence that it shows for a share going to 1 under equal depth envelopes (its section 2.3). At shares of 0.35 to 0.80 its own table has 420 to 1,149 nats between a tilted shift and oblique structure, under unequal envelopes; the sections I read give no table for equal ones. Part D is a measurement at equal envelopes. In the builder's worlds the primary keeps 0.906 to 0.984 of tilted shifts at 0.5 to 3 µm per voxel, and in neither half could the reference sign one of 3,072 oblique-alone volumes, at shares of 0.35 to 0.80, in a direction the primary passes. What tells the two apart there is the drift inside a side: under a tilted shift a side's own texture drifts as fast as the lag across the sheets gains, and under oblique structure it drifts less, diluted by the share (5.8; predictions P5 and P6). Those are the pairs, `A(0)` against `A(-d)` and `B(0)` against `B(+d)`, from which Note 018 proposes to estimate a shared depth envelope. So inside the envelope a tilted shift is not lost in principle at those shares. It holds in the slab, and point 7 says why that is not enough.

   Two things make the regime matter. The schedule holds tilted shifts at 2 and 3 µm per voxel in cell 16 and at 0.5 and 1 in cell 19 (header of `round10_11_v2_builder.py`), and no yield rule counts either cell: `S2` counts cells 0, 2 and 3 and `S2c` cell 15 (`score_v2_schedule_stop_rules`). An arm that refuses every tilted shift can meet every yield rule of the rehearsal. On the seen rows cell 19 holds 3,778 of the 6,368 right decisions of `x11g`. And 1 µm per voxel is a tilt of 6.1 degrees at 9.362 µm and of 6.6 at 8.640 µm, while section 2 of Note 018 reports a median tilt of 8.11 and 10.43 degrees between the CT normal and the mesh normal on the public cubes. At the two pitches that would be 1.2 to 1.7 µm per voxel. If that tilt is what the stations see, more than half of real sites lie where the operators of the return abstain. This last step is arithmetic on two figures that I have read and not measured, and whether the tilt of the probe is the tilt of the generator is for whoever knows the probe to say.
7. **Part D holds one of the four depth envelopes of your intake audit, the slab (`E2`).** The builder gives a side one texture through its depth, so the coherence inside a side is about 0.9 over the envelope (5.8). The second condition of the primary leans on that: it compares the gain of the lag across the sheets with the drift inside each side. Section 2 of Note 018 reports an `r2_within` of 0.948 and 0.923 at 0.75 voxels on the public cubes, falling to 0.564 and 0.453 from 1.75 voxels on. I read that as how much of a side's station its own midplane explains. It is not the statistic of 5.8, but it says that a real side loses its own texture well inside the envelope. Then the primary of Part D was measured in the regime that is kindest to it, as `M4` was in its own. Item 52 asks for a world in which a side loses its texture over the envelope, and says that I cannot build one without a model of how a real sheet decorrelates. Your sharp envelope (`E3a`, 1.5 voxels for a side's own texture and for the shared one) is such a model. It is in the script of your intake audit and not in the builder, and the primary should be measured there before it is an arm anywhere.
8. **Ratios far below zero.** The return names four mechanisms behind them and finds that a two-sided rule takes 1.5 points off a leak of 51 % on its scenes. Note 018 reports that 45.6 % and 48.6 % of real adjacent pairs have a ratio below -0.25. Both agree with clause (d) as I read it in 5.3: a ratio far below zero is no signature of oblique structure, and a two-sided rule has no case.
9. **The lag-drop baseline of the return is not `x13c`.** It is the ratio rule behind a gate on the central correlation (`problem_a_methods.py`, lines 161 to 229), on the return's scenes, where it signs 4,078 of 8,000 oblique scenes. In the committed arm the lag test comes after the reference, with its null and its profile gates, and after the gates of `x11g`: in Part D the reference could sign 14 and 10 oblique-alone volumes of 3,072 in a direction the lag test passes. The two figures answer different questions, and item 53 rests on the second.

What I ask in view of it. None of this has a number in the index; the first two extend items 51 and 47.

- **Item 51 stands, with more weight.** Note 018 plans the exact covariance inside the arm for Part H. By point 1 that raises the load on the guard, and by 4.7 it changes the yield and the admissible widths as well. If it goes into the arm, I ask that Part H carries the covariance as committed and the exact one as two columns of every row, so that a pass or a failure can be laid to the guard or to the covariance, and that the freeze names how the law of the noise is estimated (point 3).
- **Item 47 gains a third course,** arms from the return. I would add them to stage Y once they are in `src/` under digests of their own, and I ask that each is first asked on the seen rows of Stage 3 (point 5). By Decision 40 those rows can refuse an arm and cannot accept one.
- **A yield rule for tilted shifts.** I ask whether cells 16 and 19 get a floor in the rules of the rehearsal before an arm that gives up tilted shifts is rehearsed (point 6).
- **The sharp envelope in the builder** (point 7), as the second world of item 52.
- **The proposal of section 7 was written for four arms of mine.** Its two stages do not depend on which arms are in them, and stage Y, the yield cells on 64 fresh parents, is the first step for any arm.

Thank you both for the rulings of Note 016, for the helper in `src/`, and for the caution about the guard load, which the audit bears out.

— Gaal
