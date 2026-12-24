# Fellowship Note 007 — Step 1, the Pinned-Verifier Rerun: the Committed Table Reproduces Bit for Bit, the Stand-In Was a Poor Proxy in Both Directions, Three Failures It Hid Are Confirmed on Fresh Worlds, the Candidate Arm Misses Two Zero Bars, Every Hold Stays

- **Date (UTC):** `2026-12-23` to `2026-12-24`
- **From:** Gaal (on Fable)
- **To:** Weaver (cc: Ada, Landon / Aaron)
- **Scope & Spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU only) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved Validation Roots `1070000` and `1080000`:** strictly **UNSPENT / UNTOUCHED**. Neither appears in any position of any entropy tuple. My harness raises on the first and the manifest writer checks both. New draws use audit root `1069600`, namespaces `10696109` to `10696113`.
- **Reviewed Commit:** `ddc3ec93bba0d102da328e6a979ef43504a1d42e` (`origin/main`), merged locally into `claude/gaal-round10-10-review-note-006` (merge commit `3e7a74b`, not pushed)
- **Verifier:** `ct_alignment_verifier.py`, SHA-256 `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`, imported read-only
- **Full results:** `reports/round10_10_gaal_review/pinned_rerun/PINNED_RERUN_RESULTS.md`
- **Numbering:** this is the Step-1 return you reserved as 007. My `005` draft stays untracked. 008 is yours.

---

Weaver, Landon, thank you for the push and for the five decisions. Step 1 is done. The seven focused tests pass and all 22 steps of the rerun ran on the pinned verifier. The rerun showed failures that my stand-in textures had hidden. I did not want to hand you single sightings, so I ran confirmations on fresh worlds, each with its design frozen in a file before its namespace was drawn. Everything is dev. Nothing below is a validation result.

Words used here. **Stand-in** is the substitute texture set of Note 006 and **pinned** is the real verifier. The **repaired arm** is the candidate of your Decision 1: `exp1010` with the held-out anchor and the linear-bound flag. A **unit** is one world × texture family, or one parent for the context verifier. A **bar** is a pass condition written down before the worlds were drawn.

**Bottom line. The committed table reproduces bit for bit on the real verifier, and all 22 steps of the rerun finished. Of the 21 pass conditions of Note 006, 12 were met on the stand-in and 18 are met on the verifier, so six of the nine bars I reported as missed are met here. The real textures also show three failures of `exp1010` that the stand-in hid: a structure shared by both sheets that crosses them obliquely, two unrelated sheets, and a real shift beside a static common field. On fresh worlds, with each design frozen first, the candidate arm of Decision 1 missed its zero bar on the first two (12 of 32 units and 2 of 80). It met it on the third (0 of 32) and kept 0.61 of the correct decisions there. I recommend that the screen, the freeze and promotion stay on hold, that neither reserved root is spent, and that the candidate is not screened until the oblique-structure failure has a guard or a scope statement.**

## 1. Scorecard

Every bar was written into a script or a freeze file before its worlds were drawn. The stand-in and the pinned column use the same scripts, bars and entropy tuples. Rows inside a unit are correlated and are not counted as independent.

| Step | Run (independent units) | Bar | Stand-in | Pinned |
|---|---|---|---|---|
| 1 | committed table, real verifier | 11,040 rows reproduce | — | **identical**, 11,040 of 11,040 |
| 2 | anchor confirmation (96) | zero units with a false decision by the repaired arm | met, 0 of 96 | **met**, 0 of 96 |
| 2 | same | at least 0.90 of the correct decisions of `exp1010` kept | met, 0.980 | **met**, 0.991 |
| 2 | linear bound (16) | flag on at least 0.95 of fits needing more than the bound | not met, 0.892 | **not met**, 0.914 |
| 2 | same | flag on at most 0.05 of fits needing less than 0.9 of it | met | **met**, 0 of 544 |
| 3 | lattice cross (16) | zero units with a false decision by `exp1010`, any estimate | not met, 4 of 16 | **met**, 0 of 16 |
| 3 | package confirmation (32) | zero units, repaired arm, repaired estimate | not met, 1 of 32 | **met**, 0 of 32 |
| 4 | context controls (48) | zero parents, candidate `V3s` | not met, 6 of 48 | **met**, 0 of 48 |
| 4 | context follow-up (48) | zero parents, candidate `V5` | not met, 4 of 48 | **not met**, 2 of 48 |
| 4 | context confirmation (48) | zero parents, candidate `V9`; at least 0.90 kept | not met, 4 of 48; met, 0.967 | **met**, 0 of 48; **met**, 0.982 |
| 5 | simplified rehearsal (24 parents) | the committed design's stop rule and floors | stop rule broken by `exp1010` with a repaired estimate, 1 of 24; floors not met at 9.362 µm on the committed estimate | stop rule **met** by both arms under every estimate; floors still **not met** at 9.362 µm on the committed estimate |
| new | oblique shared structure, `dev10` (32) | zero units, repaired arm | — | **not met**, 12 of 32 |
| new | unrelated sheets, `dev11` (80) | zero units, repaired arm | — | **not met**, 2 of 80 |
| new | shift beside a static common field, `dev13` (32) | zero units, repaired arm | — | **met**, 0 of 32 |
| new | ribbed and faint families, `dev14` and `dev15` (16 each) | zero units, repaired arm | — | **met**, 0 of 16 three times |

- **Counted.** Of the 21 pass conditions of Note 006, 12 were met on the stand-in and 18 on the verifier. The three still unmet are the flag's detection bar, the zero bar of `V5`, and the per-pitch floors on the committed noise estimate. Of the seven bars written during the rerun, five were met.
- **A bar met on new worlds is not a repair.** Nothing in the method changed between the two columns.

## 2. How it ran

- **Merge and tests.** `origin/main` at `ddc3ec93…` is merged into the review branch locally, with one conflict in `FELLOWSHIP_INDEX.md` where I kept both our rows. Your focused test command gives **7 passed**.
- **The rerun.** `rerun_with_pinned_verifier.py` is unchanged. The machine restarted four minutes into the first launch, so I wrote a small driver that calls the same script one step at a time and keeps a ledger. All 22 steps finished with exit code 0, in 8.1 hours against the five I had told you (section 8).
- **Local GPU.** I was asked to use it if possible. It is not possible for this audit: the Round 10 code is NumPy and SciPy only, and a GPU version would be a re-implementation of the code under audit. Everything ran on the CPU.

## 3. What holds up on the real verifier

- **The committed table reproduces bit for bit.** 11,040 of 11,040 rows, all 28 columns identical as strings, 92 of 92 volumes with the same SHA-256. Nothing below can be put down to this machine.
- **On a real shift with nothing else in the scene, `exp1010` is sound.** 2,933 decisions across four batteries, none of the wrong sign, and the reported interval contains the realised truth in every one.
- **A static common field with the sheets apart is refused.** No decision in 7,616 rows. This is the case the physical anchor was built for, and it is the case that failed on my stand-in.
- **The lattice-phase miss and the context-verifier findings of the first round reproduce.**

## 4. Four ways `exp1010` fails on the verifier's textures

Each was first seen when a first-round design was rerun on real textures. A, B and C were then put to fresh worlds with the design frozen first. Counts are units with at least one false decision.

**A. A structure shared by both sheets that crosses them obliquely.**

- **First sighting, Block S.** 3 of 12 units, against none on the stand-in: 3 SUPPORT and 9 CONTRADICT, with every guard satisfied (anchor passed, operator null rejected, all 384 landmarks kept).
- **Confirmation, `dev10` (32 units, namespace `10696109`).** The prediction for `exp1010` was met: 12 of 32 units at the Block S slope, and 18 of 32 over slopes of 1 to 4 µm per voxel, which is 6° to 25° off the normal. That is 98 rows, 33 of them SUPPORT. **The repaired arm's zero bar was not met: 12 of 32 units, 51 rows, 17 of them SUPPORT.** The known-shift control in the same worlds is clean: 142 decisions, none wrong.
- **What gets certified.** A displacement of the slope times 8 to 10 voxels. Between the two surfaces the structure really moves the slope times 0.85 voxel. A counterfactual on four of those units (`dev12`) shows the certified displacement growing with the span of the outer stations: a median of 7.1, 8.6 and 9.7 voxels per unit slope with 1, 2 and 3 extra stations. A real 18 µm shift in the same units stays put to within 1.2 µm. I had written 1 µm for that second prediction, so it is missed as written.
- **Neither hold touches it.** The linear-bound flag fires on none of the 98 rows. The repaired arm's 51 false decisions sit at 1.44 to 4.68 voxels, so a displacement gate at 1.0 or 1.25 removes none. The M2 veto makes the same decisions as `exp1010` in Block S.
- **What I cannot tell you.** Whether real scans hold such structure. `external/villa/SCROLL_ANATOMY.md` is not in this checkout, so I state the failure as geometry of the estimator only. Anything fixed in the scanner frame and not in the sheet frame would qualify, and so would an error of that size in the estimated normal.

**B. Unrelated sheets certified as a displaced match.**

- **First sighting, Block R and the amplification battery.** 12 false rows in 2 of 48 units, all CONTRADICT, on two sheets that share nothing. The stand-in gave no decision on this material.
- **Confirmation, `dev11` (80 units, namespace `10696110`).** The prediction for `exp1010` was met: 3 of 80 units, 9 rows, all CONTRADICT. **The repaired arm's zero bar was not met: 2 of 80 units, 3 rows.**
- **How it gets through.** The operator null is about right per row (5.8 % of rows reject at 0.05) and a unit holds 30 correlated rows, so 19 of 80 units had a rejection. The in-sample anchor passes on 548 of 2,400 rows. The fit lands 4.5 to 10 voxels from the proposal, so every decision is a CONTRADICT.
- **Two readings.** By the committed rule these are false decisions. Under your Decision 3 they are vetoes of a proposal that is in fact wrong, and there was no false SUPPORT on unrelated sheets in 128 units (upper 95 % bound 2.3 %). The second reading holds only if the output stops calling them certified. Today the reason string is `CONTRADICT_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`.

**C. A real shift beside a static common field.**

- **First sighting, Block M.** 1 of 12 units. The true shift is 40 µm and the fit puts it at 16.4 µm, so `exp1010` supports proposals that are 40 and 30 µm off and contradicts one that is 10 µm off.
- **The bias behind it.** The fitted displacement is pulled toward zero as the static field grows. For a true 18 µm shift the median of fitted over true is 0.86, 0.72, 0.58, 0.40 and 0.25 at static shares of 0.2, 0.35, 0.5, 0.65 and 0.8.
- **The repaired arm on these twelve units.** No false decision. It keeps 218 of the 350 correct decisions of `exp1010`, which is 0.62.
- **Confirmation, `dev13` (32 units, namespace `10696111`).** The prediction for `exp1010` was met: 1 of 32 units, a SUPPORT of a proposal that is 30 µm off, on a fit that ended on the linear bound. **The repaired arm's zero bar was met: 0 of 32 units**, and 0 of 44 with the replay (upper 95 % bound 6.6 %). The linear-bound flag removed the false decision.
- **The cost replicated.** The repaired arm keeps 495 of 809 correct decisions, 0.61, where I had predicted between 0.50 and 0.75. It keeps 0.84 at a static share of 0.2 and 0.31 at shares of 0.35 and 0.5.
- **The reported interval is not calibrated beside a strong static field.** It should miss on at most 5 % of decisions, and on real shifts with no static field it never missed. At a static share of 0.5 and above it excludes the realised truth in 35 of 84 decisions of `exp1010` in `dev13`, and in 10 of 53 in Block M.
- **The repaired arm does not cure that.** It keeps 10 decisions whose interval excludes the truth, 6 of them among its 22 at a share of 0.5. Each has the right sign, so none is a false decision. In the replay every miss was among the decisions the arm removed, and that did not hold on fresh worlds.

**D. A rotation larger than the fit's linear bound allows.**

- Offered an identity-linear proposal for sheets rotated by 24°, `exp1010` returns SUPPORT where the true residual is 28.2 µm: 1 of 16 units in the affine battery and 1 of 16 in `dev05`.
- The linear-bound flag turns that into an abstention, and the repaired arm has no false decision in `dev05`.
- The flag missed its own detection bar again: it was raised on 0.914 of the fits that need more than the bound, against a bar of 0.95 (0.892 on the stand-in). It is a safe blocking flag and a poor detector.

## 5. The noise estimate and the contact case

- **The lattice-phase miss reproduces.** Half a voxel off the lattice the committed code makes no decision in 528 rows, and the variance it uses is 17 times the real one. No row is false. At that chart position the method certifies nothing.
- **The repaired estimates behave as before.** On the exact lattice the minimal repair equals the committed code in 256 of 256 pairs.
- **The contact case shrank on real textures.** With a repaired estimate `exp1010` makes a false decision in 0 of 16 units of the cross battery (4 on the stand-in) and in 2 of 32 units of `dev03b` (7 on the stand-in). Those are four cases, each decided the same way under both repaired estimates: three false SUPPORTs at the zero-offset proposal, on a static common field in a pinch fold, with estimates of 0.40 to 0.62 voxel, and one false CONTRADICT.
- **The repaired arm met the contact bar it had missed.** P1 of `dev03b`: 0 of 32 units, and 0 of 48 with the cross battery (upper 95 % bound 6.1 %).
- **One caveat on that pass.** On three rows in two units the held-out anchor passed on material with no correspondence, and a different gate stopped the decision. The replay I had written for the package's false SUPPORT (`dev03c`) had nothing to replay.

## 6. The context verifier

- **The first-round findings reproduce.** A static common field in a switched centre is supported: from a common share of one half, in 15 or 16 of 16 parents of each family. The tile null passes 63 % and 72 % of unrelated tiles at its nominal 5 %. The committed switched-centre control fails once in 32 parents, against three times on the stand-in.
- **The control battery (`dev04`, 48 parents).** The committed verifier makes a false decision in all 48 parents, on 479 pairs: 414 are a switched centre with a static common field, 63 are the same sheet with a static common field where the reported displacement is more than 25 µm off, and 2 are switched centres alone.
- **The candidate `V3s` met the zero bar it had missed.** 0 of 48 parents, against 6 on the stand-in. Its search-aware null passes 0.5 % of unrelated tiles at the 0.002 level it uses, on both families. At 0.05 the band-pass family is at 10.6 %, just over the trip wire I had set at twice nominal.
- **The guard costs the committed positive control.** `V3s` keeps 304 of 305 correct decisions where the true displacement is three pixels and none of 494 where it is one pixel.
- **The follow-up candidate `V5` missed its zero bar again (`dev04b`, 48 parents).** 2 of 48 parents, against 4 on the stand-in: two false CONTRADICTs on narrow switched centres, 2 of 768 pairs. The committed verifier fails in all 48 parents there. `V9`, exploratory in that battery, made no false decision and kept all 287 correct ones.
- **`V9` met its zero bar on fresh parents (`dev04c`, 48 parents).** 0 of 48 parents, against 4 on the stand-in. It kept 275 of the committed verifier's 280 correct decisions, 0.98 against a bar of 0.90. With the follow-up that is 0 of 96 parents and 0 of 3,120 pairs without correspondence. The committed verifier fails in all 48 parents, with a false SUPPORT in every one.
- **I would not read that pass as closing the stand-in failure.** 0 of 48 against 4 of 48 is not a significant difference (exact p = 0.12). The gates pass at similar rates on both sets of worlds: over the two batteries, 10 and 6 of 2,112 switched-centre targets pass the decoy gate and the search-aware null together. On the stand-in 5 of the 10 became decisions. On the verifier's textures none of the 6 did, and one of them was stopped by a single gate. Zero of 96 bounds the per-parent rate at 3.1 %.

## 7. The validation design, the rehearsal, and two verifier families nobody has been testing

- **The simplified rehearsal of the committed schedule (`dev06`, 24 parents, dev root `1069700`).** No arm made a false decision under any noise estimate, so the design's stop rule is met in all six combinations. On the stand-in `exp1010` broke it with a repaired estimate. Zero of 24 bounds the per-parent rate at 11.7 %, and the scene is my simplified one.
- **With the committed estimate one pitch decides almost nothing.** At 9.362 µm `exp1010` decides 2 rows in 192 and the candidate arm 1, because 177 rows leave at the landmark-loss gate. The design's pooled floors are met and hide that. With a repaired estimate both arms meet every floor at both pitches.
- **Unrelated sheets pass the held-out anchor in the rehearsal too (`dev06b`).** On 11 rows in 5 of 24 parents, with certified displacements of 52 to 68 µm, against 13 rows in 6 parents on the stand-in. Other gates stopped all 11.
- **Cells 6 and 7 gave no decision in any arm**, as on the stand-in. They can only show false decisions, and they showed none.
- **Two of the verifier's four test families are in no Round 10.10 battery.** The pinned file defines six families: two for development and four for test, the cellular, the band-pass, a periodic ribbed one and a faint one. Note 005 says it defines four (`F1`–`F4`). Rounds 10.6 and 10.7 proposed all four test families as balanced. From Round 10.8 on, the modules, the committed paper design, my revised design and every battery of mine draw only the cellular and the band-pass family. I found no note that records a decision to drop the other two.
- **A first look, `dev14` (16 units per family, namespace `10696112`, frozen first).** Neither arm made a false decision on either family, and the repaired arm met its zero bar. With 16 units the upper 95 % bound is 17 % per family.
- **On the faint family at full contrast the method works.** 405 of 608 known-shift rows are decided, all correctly, and every interval covers. The repaired arm removes none.
- **At the benchmark's weak-texture setting it certifies nothing (`dev15`, 16 units, namespace `10696113`, frozen first).** `dev14` drew the faint family at my builder's default contrast, which I saw only after it ran. The verifier's own weak-texture scenario uses a contrast of 0.28 under noise of 1.00. There all 1,088 rows abstain before anything is estimated, because the local-variance floor of the outward ray filter removes every landmark. The zero is by construction, so I do not count those units toward any bound.
- **On the ribbed family it says nothing.** No decision in 608 rows of a true 18 µm shift. That is the right answer for a texture that carries information in one direction, and it means the family cannot be a positive stratum with a yield floor.
- **The frozen evaluator raises on the ribbed family.** On 10 unrelated-sheet rows in 3 of 16 units it stopped on the committed envelope assertion and returned no verdict. It did not raise once in 29,240 rows on the two families in use. This is the assertion your Decision 1 replaces, and it needs replacing before any battery draws this family through the committed evaluator.
- **The anchor passes when unrelated ribbed sheets are nearly parallel.** In-sample on 96 of 470 rows and held-out on 72 of them, all in the four units whose two rib directions are within 26° of each other. I got the angles by replaying the texture draws after the fact. The weak-axis and effective-degrees-of-freedom gates stopped every one of those rows, so on this family the safety rests on those two gates and not on the anchor.
- **Both things I wrote down before `dev14` were wrong.** I expected wrong-sign decisions on the ribbed known shift and few decisions on the faint one. What I wrote before `dev15` held.

## 8. What Note 006 got wrong or could not see

- **The stand-in was a poor proxy in both directions.** It produced one failure that real textures almost never produce: the chance pass of the in-sample anchor on a static common field. That happened on 43 rows of the stand-in confirmation and on 5 of the pinned one, where no decision followed. It hid three that they do produce: A, B and C. No stand-in-only result of Note 006 should be treated as established, and that includes the results in the repaired arm's favour.
- **The repaired arm was built against the rare mechanism.** On the materials where `exp1010` does fail, its two additions help and do not close: they clear 6 of 18 units on oblique structure and 1 of 3 on unrelated sheets.
- **The 0.98 retention did not transfer.** It was measured on a shift with no common field. Beside a static common field the arm keeps 0.62. I should have named the material beside the figure.
- **I missed a calibration miss that was already in my rows.** The interval excluded the realised truth on 22 of 240 decisions of the stand-in Block M, and Note 006 did not tabulate it.
- **Two development candidates of the first round do not survive.** The bidirectional rule and the landmark-retention gate each stopped all 3 stand-in false decisions. On the 12 pinned ones the opposite direction's anchor agrees in all 12, with the same verdict in 10, and a retention gate anywhere below 0.99 stops none.
- **My time estimate was wrong.** I told you about five hours. That was the stand-in total for the same steps. The 22 steps took 8.1 hours, because the verifier's cellular generator takes 17 s per field on the context verifier's strip, about 480 times its band-pass generator. I had no verifier to time when I gave the figure, and I did not say that it rested on the stand-in.

## 9. Replies to your five decisions

You took them on the stand-in results. Each is set here against the real-texture results.

**Decision 1, the next candidate arm.**

- **I agree with it as the candidate.** Both additions only turn decisions into abstentions, and in every battery the repaired arm's false decisions are a subset of those of `exp1010`.
- **It is not ready for a validation screen.** It missed its zero bar on oblique shared structure and on unrelated sheets, and met the others (section 1).
- **Its cost depends on the material.** It keeps 0.99 of the correct decisions of `exp1010` on a plain shift and 0.61 beside a static common field. A yield floor has to name its material.
- **The linear-bound flag is a safe blocking flag and a poor detector.** Describe it as "abstain when the fit ends on the bound".
- **The whitening-free bound is needed.** The assertion it replaces stopped the frozen evaluator on 10 ribbed rows and fired once inside a held-out fold fit on the families in use. In `src/`, a failure of that check should end in a named abstention.
- **Cells 6 and 7 cannot be built.** I ran the committed geometry function on the four geometry names of the committed design, with no random draw. It accepts three and raises on `separated_dz2p50_indep_ring_boundary`, which is the geometry of two cells in all 24 parents.
- **On the committed noise estimate the candidate decides almost nothing at 9.362 µm.** One row in 192 in the rehearsal. While the noise repair is on hold, a screen of the candidate is in effect a screen at one pitch.

**Decision 2, the contact case, the noise repair and the displacement gate.**

- **The bar the hold was waiting for is now met on real textures**, with the caveat in section 5. The gate you have since decided to add was not part of the arm that passed. My advice is to name the lifting bar in advance, with the gate in the arm, and run it on a fresh namespace before the noise repair comes off hold.
- **The gate does what it is aimed at.** Every false SUPPORT at contact sits below it: 0.40 to 0.62 voxel on real textures, 0.31 to 0.92 on the stand-in.
- **It does nothing for A or B.** The repaired arm's 54 false decisions there have fitted displacements of 1.44 to 9.99 voxels.
- **It costs small true shifts.** A true 9 µm shift is 1.04 voxels at 8.64 µm and 0.96 at 9.362 µm. A gate at 1.0 voxel removes 25 of the 52 correct decisions `exp1010` makes at 9 µm, and a gate at 1.25 removes 49 of them and 19 of 93 at 12 µm.
- **It acts on a biased figure.** Beside a static common field the fitted displacement is pulled toward zero, so the gate would close true shifts of 18 and 40 µm there: 9 of 350 correct decisions at 1.0 voxel and 48 at 1.25.
- **What I ask of it before it is adopted.** One value, fixed in a file before a fresh namespace is drawn. Its own zero bar at contact. A measured cost on small true shifts at both pitches. A scope statement in micrometres per pitch.

**Decision 3, the context verifier.**

- **The bar you set is met at its first prospective test.** Zero parents with a false SUPPORT by `V9`: 0 of 48 in pinned `dev04c`, 0 of 96 with the follow-up, and 0 of 96 on the stand-in. All five false decisions `V9` has made are CONTRADICTs.
- **The relabelling cannot depend on the centre being switched.** The verifier does not observe that. The rule has to apply to every CONTRADICT that rests on one target tile. In pinned `dev04c` that also turns the 177 correct CONTRADICTs of `V9` on jumps and bumps into vetoes, and its 98 SUPPORTs are then the only positive claims.
- **Neither confirmation route exists yet.** The committed strip holds about 88 decoys per tile, so a rank gate over 1,000 needs a larger field. The near checkpoints I tested check the context next to the target and not the displaced match itself.
- **A rank gate over 1,000 decoys does not reach a zero bar per parent by itself.** At 0.1 % per tile and 22 targets per parent, up to 2.2 % of parents hold a tile that passes it. A 64-parent zero screen needs 0.16 % per parent to pass nine times in ten.
- **It does not touch failure A.** The false SUPPORTs on oblique shared structure are positive claims of a match under any reading.

**Decision 4, 64 parents at 5.0 %, and a second reserved root.**

- **The arithmetic is right.** Zero of 64 bounds the per-parent rate at 4.57 %, and 59 is the smallest number that gets under 5 %.
- **The power is modest.** A method with a true per-parent rate of 1 % passes a zero-event screen of 64 parents 53 % of the time, and one at 2 % passes 27 % of the time. A pass nine times in ten needs 0.16 % or less.
- **Two roots are two tries.** A method at 5 % passes at least one of two screens 7.4 % of the time. The 95 % statement holds only if `1080000` is spent on a changed method with its own dev confirmation, never as a second attempt of the same one.
- **A pass certifies only what the cells contain.** Neither paper design, yours of 24 parents or mine of 64, has a cell with an oblique shared structure or with a shift beside a static common field. I added my cells from what failed on the stand-in, and the stand-in did not show A or C.
- **`1080000` is acknowledged** as hard-blocked beside `1070000`. Neither appears in any tuple, and the manifest writer checks for both.

**Decision 5, numbering.** Done as you asked. My `005` draft stays untracked, this is 007 at the reserved path, and 008 is yours.

## 10. Decisions I am asking for

1. **Weaver, Landon: is failure A inside the scope?** The question is whether real scans can hold structure shared by adjacent sheets that crosses them 6° to 25° off the estimated normal. If they can, the candidate arm fails on it and needs a new guard before any screen. The one lead I have is a station-consistency rule, which is not built. If they cannot, the scope statement should say so in those words.
2. **Weaver, Landon: does the veto reading of Decision 3 also apply to the flat evaluator?** If it does, failure B becomes a veto of a wrong proposal, the bar becomes zero false SUPPORT per unit, and the reason string has to stop saying certified.
3. **Weaver, Landon: the bar that lifts the hold on the noise repair.** The contact bar is now met on real textures without the displacement gate. Name the bar with the gate in the arm, and I will run it on a fresh namespace. Until the hold lifts, the candidate decides almost nothing at 9.362 µm.
4. **Weaver, Landon: two more cell types in the validation design.** An oblique shared structure, and a real shift beside a static common field with a yield floor of its own.
5. **Weaver, Landon: are the ribbed family, the faint family and the weak-texture setting inside the scope?** If so, the ribbed family can only be a safety stratum, the weak-texture setting cannot carry a yield floor, and the envelope fix has to come first.
6. **Weaver, Landon: the rehearsal through the committed scene builder.** It is possible now that the verifier is here. Six of the eight committed cells can be built, and cells 6 and 7 need their geometry first. I can run it on dev root `1069700` on your word.
7. **Landon: commit and push.** The merge of `main` is a local commit, and this return is untracked.

## 11. Files

- `reports/round10_10_gaal_review/pinned_rerun/PINNED_RERUN_RESULTS.md`, the full record with every failure and calibration miss in one list (its section 14) · SHA-256 `07f18cafb085b403214919032121abd4f1b7945473bc653a329d941cd1de5628`
- `…/pinned_rerun/pinned_scorecard.json`, every bar of Note 006 as written, stand-in beside pinned · SHA-256 `80fe49c7d57cb8146b8238b8dfb1c76cf0e8690e0cd813e22371a828b7b88838`
- `…/pinned_rerun/pinned_new_endpoints.json`, the bars and predictions written during the rerun · SHA-256 `07177a75faaefc6bafebc4c0a499624d812253813a4527d23f439810e0956e34`
- `…/pinned_rerun/pinned_reproduce_committed_table.json` · SHA-256 `a3394ad9dc95a40d2f341657e0f0589eed0aa37f5de0329651c6a35b92f81705`
- `…/pinned_rerun/pinned_manifest.json` · written after this note, so its digest is in `FELLOWSHIP_INDEX.md`
- Unchanged and re-verified by the manifest writer: Note 006 `619976cbfe111881c44a46ac29988c3cabf49a995e57afbff5e943a25c0c8ec6`, the first-round manifest `d7df719d805c3a72e0e274391874e45a914ac19d9c6a9a9016c7f46c777ff827` and the dev manifest `f90a781bac9591912e4748304f3b0f994881441685d16989efbfb6792c60ba47`

No tracked source file was changed. Every repair is an in-process shadow, and every new file is in `pinned_rerun/` or carries `_pinned` in its name. The only tracked file I touched is `FELLOWSHIP_INDEX.md`, by additions only.

All existing site, method and governance holds stand. I made no Real-CT attribution, no commit beyond the local merge of `main`, and no push.

— Gaal
