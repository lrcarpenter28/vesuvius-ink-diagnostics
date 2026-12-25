# Round 10.11, the Work Order of Note 012: the Tables Behind Fellowship Note 013

- **Date (UTC):** `2026-12-25`
- **Author:** Gaal (independent reviewer). The summary is Fellowship Note 013 in `scratch/fellowship/`.
- **Scope and spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, one BLAS thread, `-B -W error::RuntimeWarning`) · **`0` fresh validation sources** · no validation screen was executed
- **Reserved validation roots `1070000` and `1080000`:** unspent and untouched; neither was instantiated in any position. Fresh draws: `1069600|10696122` (builder audit, structure and labels only) and `1069700|10697005` (Stage 3a).
- **Repository:** `9fe8109834855ef18400f9f647ea5152b7916792`, the commit the work order names. No tracked source file was changed.
- **This file is generated.** `write_note013_results.py` lays out figures that the JSON files of this directory hold. It computes nothing of its own. Where the note and this file differ, the JSON files decide.
- **Reading the tables.** `k of n = f` is a count over rows. The independent unit is the parent: rows inside a parent are correlated and are never counted as independent. Nothing here is a validation result.

## 1. Order of events

| UTC | Event |
|---|---|
| 2026-12-25T04:14:53Z | `n13_clean_wheel_check.json`: written |
| 2026-12-25T04:18:35Z | `n13_weaver_checks.json`: written |
| 2026-12-25T04:19:29Z | `n13_part_r_parity.json`: its run starts |
| 2026-12-25T04:22:11Z | `n13_part_r_parity.json`: its run ends |
| 2026-12-25T04:25:43Z | `n13_part_r_parity.json`: its comparisons written |
| 2026-12-25T04:43:55Z | `n13_candidate_arm_run_f_audit.json`: written |
| 2026-12-25T04:50:14Z | `n13_cell9_overlap_probe.json`: written |
| 2026-12-25T04:53:09Z | `n13_builder_audit_AD.json`: written |
| 2026-12-25T04:53:11Z | `n13_builder_audit_B.json`: its run starts |
| 2026-12-25T04:53:57Z | `n13_builder_audit_B.json`: its run ends |
| 2026-12-25T04:54:14Z | `n13_builder_audit_B.json`: written |
| 2026-12-25T04:54:15Z | `n13_builder_audit_C_freeze.json`: frozen |
| 2026-12-25T04:54:22Z | `n13_builder_audit_C.json`: its run starts |
| 2026-12-25T05:04:45Z | `n13_stage3a_design_check.json`: written |
| 2026-12-25T05:05:11Z | `n13_builder_audit_C.json`: its run ends |
| 2026-12-25T05:05:13Z | `n13_builder_audit_C.json`: written |
| 2026-12-25T05:13:05Z | `n13_builder_audit_followup.json`: its run starts |
| 2026-12-25T05:14:24Z | `n13_builder_audit_followup.json`: its run ends |
| 2026-12-25T05:14:24Z | `n13_builder_audit_followup.json`: written |
| 2026-12-25T05:17:46Z | `n13_stage3a_selftest_summary.json`: written |
| 2026-12-25T05:24:31Z | `n13_tilt_height_probe.json`: its run starts |
| 2026-12-25T05:25:48Z | `n13_tilt_height_probe.json`: its run ends |
| 2026-12-25T05:25:48Z | `n13_tilt_height_probe.json`: written |
| 2026-12-25T05:28:26Z | `n13_stage3a_design_freeze.json`: frozen |
| 2026-12-25T05:28:40Z | Stage 3a, invocation 1: first unit starts (7 workers) |
| 2026-12-25T05:31:48Z | `n13_stage3a_posthoc_selftest.json`: written |
| 2026-12-25T07:32:29Z | Stage 3a, invocation 1: last unit ends (128 units run) |
| 2026-12-25T07:32:33Z | `n13_stage3a_units.json`: written |
| 2026-12-25T07:32:51Z | `n13_stage3a_summary.json`: written |
| 2026-12-25T07:33:10Z | `n13_stage3a_posthoc.json`: written |
| 2026-12-25T07:40:22Z | `n13_stage3a_replay.json`: its run starts |
| 2026-12-25T07:57:12Z | `n13_stage3a_posthoc2.json`: written |
| 2026-12-25T07:58:59Z | `n13_stage3a_replay.json`: its run ends |
| 2026-12-25T07:58:59Z | `n13_stage3a_replay.json`: written |
| 2026-12-25T08:00:44Z | `n13_stage3a_python_parity.json`: its run starts |
| 2026-12-25T08:11:44Z | `n13_stage3a_python_parity.json`: its run ends |
| 2026-12-25T08:11:44Z | `n13_stage3a_python_parity.json`: written |

A file that was written again later carries its last time. The manifest writer checks each freeze against the first world or unit drawn after it.

## 2. Every claim a script made, with its outcome

Each script states what it expects before it reads its result. All of them are listed, the missed ones included.

| File | Claim | Outcome |
|---|---|---|
| `n13_builder_audit_AD.json` | the schedule is the full 2^6 factorial of my paper design, parent index = position in the product of the six factors in their listed order | held |
| `n13_builder_audit_AD.json` | every product of one to six factor columns has mean zero over the 64 parents (my own computation; the builder's audit checks orders one to three) | held |
| `n13_builder_audit_AD.json` | every parent carries the four family blocks, in the order cellular, band-pass, faint, ribbed | held |
| `n13_builder_audit_AD.json` | the eight audit parents are balanced on every factor and on every pair of factors (each pair of levels occurs twice) | held |
| `n13_builder_audit_AD.json` | the seed tuples of the whole schedule are distinct: 64 x (4 parent-block streams + 148 scene streams) = 9,728, and no scene code reaches the parent-block codes 9000..9003 | held |
| `n13_builder_audit_AD.json` | the audit namespace of part C (10696122) and the Stage 3a namespace (10697005) are not among the namespaces used so far | held |
| `n13_builder_audit_AD.json` | both reserved roots are refused in each of the four slots of a tuple and by the materialiser, and no SeedSequence was made while they were probed | held |
| `n13_builder_audit_AD.json` | charts are laid out at exact pitch as in my paper design (158 and 146 samples at the voxel pitch), and a chart sampled at the voxel pitch sits exactly on voxel centres or exactly half way, by the volume side | held |
| `n13_builder_audit_AD.json` | the builder's constants are those of Note 012 (P1, P2, the floors) and of my paper design (cells, geometries, observation counts, families, corners) | held |
| `n13_builder_audit_B.json` | seen world: no slot raised while it was built | held |
| `n13_builder_audit_B.json` | seen world: every slot holds the planned number of directed observations, half in each direction | held |
| `n13_builder_audit_B.json` | seen world: every entropy tuple is [root, namespace, parent, 1000 x family + 10 x cell + pitch] and every surrogate seed is the one that tuple gives | held |
| `n13_builder_audit_B.json` | seen world: the surrogate seed is one per slot and differs between slots | held |
| `n13_builder_audit_B.json` | seen world: the volume has 24 planes and the side that the pitch and the lattice position call for; its digest is the digest of the volume the sampler holds | held |
| `n13_builder_audit_B.json` | seen world: both charts of every observation are at exact pitch (the source at the voxel pitch forward and at 1.08 x pitch backward where the cell is unequal), `uv_to_rc` returns the sample indices, and the chart lies inside the volume | held |
| `n13_builder_audit_B.json` | seen world: every chart sampled at the voxel pitch sits exactly at the lattice position its parent names (0.0 or 0.5 voxel in both in-plane axes) | held |
| `n13_builder_audit_B.json` | seen world: in the separated geometry the source surface lies 1.25 voxels under the mid-plane and the destination 1.25 over it across the whole target, in both directions (the tilted cells' truth uses 2.5 voxels) | held |
| `n13_builder_audit_B.json` | seen world: the target is the disk of radius 95 um on the source chart and lies inside the buffered source mask | held |
| `n13_builder_audit_B.json` | seen world: no voxel a ring-fitted proposal was fitted on lies under the buffered target masks handed to the evaluator (every fitted cell but cell 9: the invariant the builder asserts) | held |
| `n13_builder_audit_B.json` | seen world: BUILDER INVARIANT, cell 9: no voxel the proposal was fitted on lies under the buffered target masks of the DISPLACED proposals (the builder traces new masks there and asserts nothing) | **MISSED** |
| `n13_builder_audit_B.json` | seen world: the proposals of the cells that do not fit one are laid out as designed (cell 13: 0 and 34 um; cell 14: 0, 7.55 x slope and 18 um along one line; cells 15, 16, 18, 19: the 18 um truth and 34 um short of it; cell 17: the truth, one rib period either side, 34 um short, and 0 and one period on unrelated sheets; cell 9: 12.5, 18 and 34 um along one line; every reverse proposal the negative of the forward one) | held |
| `n13_builder_audit_B.json` | seen world: the claimed class is CORRECT exactly when the claimed median error is 25.0 um or less; rows without correspondence carry no error | held |
| `n13_builder_audit_B.json` | seen world: cell 12 (24 degree rotation error) realises WRONG in every observation | held |
| `n13_builder_audit_B.json` | seen world: cells 16 and 19 (truth written into the builder), cellular and band-pass families: the error measured by registration is within 1.5 um of the claimed error on every row, and the measured class is the claimed class wherever the claimed error is more than 3.0 um from the tolerance | held |
| `n13_builder_audit_B.json` | seen world: cells 0, 2 to 7 and 12 (truth from the committed displacement field), cellular and band-pass families: the error measured by registration is within 3.0 um of the claimed error on every row, and the measured class is the claimed class wherever the claimed error is more than 3.0 um from the tolerance | held |
| `n13_builder_audit_B.json` | seen world: cell 15, cellular and band-pass families: the registered displacement lies along the labelled 18 um shift, between 10.7 and 19.0 um (the static shared texture, 0.35 of the variance, pulls a correlation peak towards zero displacement by at most 0.35 x 18 um), within 1.5 um across it, and the measured class is the claimed class | held |
| `n13_builder_audit_B.json` | seen world: in the tilted cells the surface-to-surface displacement of a real 18 um shift is the shift plus 2.5 voxels x slope, along or across the shift as labelled (direction read at slopes 2 and 3, where the offset is 5 um or more) | held |
| `n13_builder_audit_B.json` | seen world: a slot built twice in one process is bit-identical (volume, proposal, masks, surface intensities, truth) | held |
| `n13_builder_audit_B.json` | seen world: a slot built in another process has the same digest (volume, proposal, masks, surface intensities, truth) | held |
| `n13_builder_audit_C.json` | audit worlds: no slot raised while it was built | held |
| `n13_builder_audit_C.json` | audit worlds: every slot holds the planned number of directed observations, half in each direction | held |
| `n13_builder_audit_C.json` | audit worlds: every entropy tuple is [root, namespace, parent, 1000 x family + 10 x cell + pitch] and every surrogate seed is the one that tuple gives | held |
| `n13_builder_audit_C.json` | audit worlds: the surrogate seed is one per slot and differs between slots | held |
| `n13_builder_audit_C.json` | audit worlds: the volume has 24 planes and the side that the pitch and the lattice position call for; its digest is the digest of the volume the sampler holds | held |
| `n13_builder_audit_C.json` | audit worlds: both charts of every observation are at exact pitch (the source at the voxel pitch forward and at 1.08 x pitch backward where the cell is unequal), `uv_to_rc` returns the sample indices, and the chart lies inside the volume | held |
| `n13_builder_audit_C.json` | audit worlds: every chart sampled at the voxel pitch sits exactly at the lattice position its parent names (0.0 or 0.5 voxel in both in-plane axes) | held |
| `n13_builder_audit_C.json` | audit worlds: in the separated geometry the source surface lies 1.25 voxels under the mid-plane and the destination 1.25 over it across the whole target, in both directions (the tilted cells' truth uses 2.5 voxels) | held |
| `n13_builder_audit_C.json` | audit worlds: the target is the disk of radius 95 um on the source chart and lies inside the buffered source mask | held |
| `n13_builder_audit_C.json` | audit worlds: no voxel a ring-fitted proposal was fitted on lies under the buffered target masks handed to the evaluator (every fitted cell but cell 9: the invariant the builder asserts) | **MISSED** |
| `n13_builder_audit_C.json` | audit worlds: BUILDER INVARIANT, cell 9: no voxel the proposal was fitted on lies under the buffered target masks of the DISPLACED proposals (the builder traces new masks there and asserts nothing) | **MISSED** |
| `n13_builder_audit_C.json` | audit worlds: the proposals of the cells that do not fit one are laid out as designed (cell 13: 0 and 34 um; cell 14: 0, 7.55 x slope and 18 um along one line; cells 15, 16, 18, 19: the 18 um truth and 34 um short of it; cell 17: the truth, one rib period either side, 34 um short, and 0 and one period on unrelated sheets; cell 9: 12.5, 18 and 34 um along one line; every reverse proposal the negative of the forward one) | held |
| `n13_builder_audit_C.json` | audit worlds: the claimed class is CORRECT exactly when the claimed median error is 25.0 um or less; rows without correspondence carry no error | held |
| `n13_builder_audit_C.json` | audit worlds: cell 12 (24 degree rotation error) realises WRONG in every observation | held |
| `n13_builder_audit_C.json` | audit worlds: cells 16 and 19 (truth written into the builder), cellular and band-pass families: the error measured by registration is within 1.5 um of the claimed error on every row, and the measured class is the claimed class wherever the claimed error is more than 3.0 um from the tolerance | **MISSED** |
| `n13_builder_audit_C.json` | audit worlds: cells 0, 2 to 7 and 12 (truth from the committed displacement field), cellular and band-pass families: the error measured by registration is within 3.0 um of the claimed error on every row, and the measured class is the claimed class wherever the claimed error is more than 3.0 um from the tolerance | **MISSED** |
| `n13_builder_audit_C.json` | audit worlds: cell 15, cellular and band-pass families: the registered displacement lies along the labelled 18 um shift, between 10.7 and 19.0 um (the static shared texture, 0.35 of the variance, pulls a correlation peak towards zero displacement by at most 0.35 x 18 um), within 1.5 um across it, and the measured class is the claimed class | **MISSED** |
| `n13_builder_audit_C.json` | audit worlds: in the tilted cells the surface-to-surface displacement of a real 18 um shift is the shift plus 2.5 voxels x slope, along or across the shift as labelled (direction read at slopes 2 and 3, where the offset is 5 um or more) | **MISSED** |
| `n13_builder_audit_C.json` | audit worlds: a slot built twice in one process is bit-identical (volume, proposal, masks, surface intensities, truth) | held |
| `n13_builder_audit_C.json` | audit worlds: the eight blocks of parent 0 built again in another task have the same digests | held |
| `n13_cell9_overlap_probe.json` | control, cell 8 (the ring fit itself): no fit voxel lies under the masks, trimming removes nothing, and the two evaluations are identical in every cell | held |
| `n13_cell9_overlap_probe.json` | cell 9: fit voxels lie under the masks of every displaced proposal (the builder finding), and trimming the touching pixels removes all of them | held |
| `n13_cell9_overlap_probe.json` | cell 9: no verdict and no reason of any layer (exp1010 under NX, x11, x11g, x13c, the one-ratio shadow) differs between the masks as built and the trimmed masks | held |
| `n13_builder_audit_followup.json` | part T: on the large disk the registered displacement of cells 16 and 19 is within 0.5 um of the builder's displacement on every row | **MISSED** |
| `n13_builder_audit_followup.json` | part M: on the pixels where both surfaces are 0.75 voxel or more from the mid-plane, the mean difference to the claimed error is within 0.8 um of zero in each of cells 2, 3 and 4 | **MISSED** |
| `n13_builder_audit_followup.json` | part M: the two rows of cell 3 that measured CORRECT in part C measure WRONG, as the builder claims, on the separated pixels | **MISSED** |
| `n13_builder_audit_followup.json` | part M: on the close pixels the measured error is lower than on the separated pixels in the mean, in each of cells 2, 3 and 4 | **MISSED** |
| `n13_tilt_height_probe.json` | the charts this script reads through the volume at the builder's heights equal the builder's own within 1e-09 | held |
| `n13_tilt_height_probe.json` | read 2.25 voxels from the mid-plane, the mean difference along the shift between the registered displacement and the builder's rule is within 0.1 um of zero | held |
| `n13_stage3a_design_check.json` | the builder's schedule has 64 parents, its six factors are in the order this script assumes, and the level of every factor in every parent is the bit of the parent index this script reads | held |
| `n13_stage3a_design_check.json` | the fraction has 16 parents and is the list written by hand before the script was run | held |
| `n13_stage3a_design_check.json` | every factor is at each level in 8 parents; every pair of factors is at each of its four level pairs in 4 parents; every three factors are at each of their eight level triples in 2 parents | held |
| `n13_stage3a_design_check.json` | lattice position, noise model and faint corner with any one of the three sign factors form a full 2^4 (16 distinct level combinations in 16 parents) | held |
| `n13_stage3a_design_check.json` | the defining relation is I = ABCE = ABDF = CDEF: three words of length four, none shorter, so the fraction has resolution IV and no main effect is aliased with a two-factor interaction | held |
| `n13_stage3a_design_check.json` | on the 16 parents the product of the four factor columns of every defining word is +1 in every parent (the fraction is the principal one, holding parent 0) | held |
| `n13_stage3a_design_check.json` | the other 48 parents are the three other cosets of the same relation, 16 parents each (what Stage 3b would draw) | held |
| `n13_stage3a_design_check.json` | one parent holds 980 directed observations over four family blocks and two pitches; 16 parents hold 15,680; every cell 0..19 is in at least one family block | held |
| `n13_stage3a_design_check.json` | the stage's entropy tuples are distinct (16 x (4 + 148) = 2,432), all under root 1069700 and namespace 10697005, and no reserved value is in any position | held |
| `n13_stage3a_selftest_summary.json` | the pipeline ran on the 136 observations of the seen world with no build failure and no evaluation that raised | held |
| `n13_stage3a_selftest_summary.json` | every unit resolved the backend to rust | held |
| `n13_stage3a_selftest_summary.json` | the row table reads back with its types as it was written (checked cell by cell when written) | held |
| `n13_stage3a_selftest_summary.json` | the stop rules computed by this script equal the scorer's on these rows | held |
| `n13_stage3a_selftest_summary.json` | no layer signs a false decision on the seen world | held |
| `n13_stage3a_summary.json` | the stage ran as frozen: 128 units, every planned observation built and evaluated (15,680 rows), no slot failed to build and no evaluation raised | held |
| `n13_stage3a_summary.json` | every unit resolved the backend to rust, and every entropy tuple is under root 1069700 and namespace 10697005 with no reserved value in any position | held |
| `n13_stage3a_summary.json` | the stop rules computed by this script, without rounding before a comparison, equal the scorer's in every count and every flag | held |
| `n13_stage3a_summary.json` | S1: no parent holds a false decision of x13c (any family, cell, pitch, noise model, direction) | held |
| `n13_stage3a_summary.json` | S2: on cells 0 and 2 pooled the SUPPORT fraction of realised CORRECT, and on cell 3 the veto fraction of realised WRONG, are 0.25 or more at each pitch (cellular, band-pass and faint families) | held |
| `n13_stage3a_summary.json` | S2, correlated noise alone: the same two fractions are 0.15 or more at each pitch | held |
| `n13_stage3a_summary.json` | S2b: each of cells 0, 2 and 3 realises its intended class in 0.60 or more of its observations at each pitch | held |
| `n13_stage3a_summary.json` | S2c: cell 15, true proposal: SUPPORT 0.20 or more at each pitch and 0.25 or more pooled, or 0.45 or more of the reference's SUPPORTs | held |
| `n13_stage3a_summary.json` | the one-ratio shadow: no parent with a false decision, and half or more of the correct decisions that x13c gave up as unavailable come back | held |
| `n13_stage3a_replay.json` | a. the as-built pass reproduces the stage's rows of cell 9: the same worlds (digests, seeds, masks) and the same value in every column the arm returns | held |
| `n13_stage3a_replay.json` | a. two whole units run again through the frozen worker reproduce the stage table in every column but the seconds | held |
| `n13_stage3a_replay.json` | b. fit voxels lie under the masks of every observation of cell 9, in the destination mask only, and taking the touching pixels out removes them all | held |
| `n13_stage3a_replay.json` | c. no verdict of x11, x11g, x13c or the one-ratio shadow changes with the trimmed masks | held |
| `n13_stage3a_replay.json` | d. the false SUPPORTs of the reference arm on cell 9 stay with the trimmed masks, and no new one appears | held |
| `n13_stage3a_python_parity.json` | the three units ran in pure Python: every row names the backend python, no slot failed to build, no evaluation raised that did not raise in the stage, and each unit has the rows it has in the stage | held |
| `n13_stage3a_python_parity.json` | pure Python and the accelerator give the same value in every column of the row table but the seconds and the name of the backend | held |
| `n13_stage3a_python_parity.json` | the rows compared hold routed envelope calls, and the four routing counters are among the columns that are equal | held |

78 held and 11 missed. The missed ones are discussed in sections 5 and 8 of the note.

## 3. Stage 3a

Design digest `a894bfd88206667d21d332f08013ab0699228c583276f73a30512841632a3fa3`. Freeze `n13_stage3a_design_freeze.json`, SHA-256 `93f7e09f675f9df875daa0267670e68d5a7a0e22f911ce8e219c393fc10ba021`, written `2026-12-25T05:28:26Z`. Row table SHA-256 `c57190fc46c86adf6910e1d1386eb343512beb4c92eb615d7267e011886b6523`.
Reading by the frozen rule: `CLEAN_AND_EVERY_STOP_RULE_MET_ON_16_PARENTS`; stop rules missed: none.

### 3.1 The 16 parents

| Parent | Lattice | Fold | Rotation | Shear | Noise | Faint corner (contrast / noise) | Cells 0+2 `SUPPORT`, 8.640 | Cell 3 veto, 8.640 | Cells 0+2 `SUPPORT`, 9.362 | Cell 3 veto, 9.362 | Signed by `x13c` | Core minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | on voxel centres | 1 | 1 | 1 | white | 1.00 / 0.40 | 9 of 12 = 0.7500 | 5 of 6 = 0.8333 | 8 of 12 = 0.6667 | 5 of 6 = 0.8333 | 111 | 58.0 |
| 5 | on voxel centres | 1 | 1 | -1 | white | 0.90 / 0.55 | 6 of 11 = 0.5455 | 2 of 6 = 0.3333 | 3 of 12 = 0.2500 | 0 of 6 = 0.0000 | 101 | 58.5 |
| 10 | on voxel centres | 1 | -1 | 1 | correlated | 1.00 / 0.40 | 6 of 12 = 0.5000 | 1 of 6 = 0.1667 | 1 of 12 = 0.0833 | 3 of 6 = 0.5000 | 42 | 62.8 |
| 15 | on voxel centres | 1 | -1 | -1 | correlated | 0.90 / 0.55 | 3 of 12 = 0.2500 | 2 of 6 = 0.3333 | 0 of 12 = 0.0000 | 3 of 6 = 0.5000 | 53 | 60.5 |
| 19 | on voxel centres | -1 | 1 | 1 | correlated | 0.90 / 0.55 | 2 of 12 = 0.1667 | 2 of 6 = 0.3333 | 3 of 12 = 0.2500 | 2 of 6 = 0.3333 | 38 | 59.3 |
| 22 | on voxel centres | -1 | 1 | -1 | correlated | 1.00 / 0.40 | 6 of 12 = 0.5000 | 4 of 6 = 0.6667 | 2 of 12 = 0.1667 | 0 of 6 = 0.0000 | 59 | 64.2 |
| 25 | on voxel centres | -1 | -1 | 1 | white | 0.90 / 0.55 | 7 of 12 = 0.5833 | 5 of 6 = 0.8333 | 7 of 12 = 0.5833 | 4 of 6 = 0.6667 | 104 | 62.0 |
| 28 | on voxel centres | -1 | -1 | -1 | white | 1.00 / 0.40 | 8 of 12 = 0.6667 | 4 of 6 = 0.6667 | 7 of 12 = 0.5833 | 3 of 6 = 0.5000 | 105 | 63.3 |
| 35 | half way between voxels | 1 | 1 | 1 | correlated | 0.90 / 0.55 | 6 of 12 = 0.5000 | 1 of 6 = 0.1667 | 3 of 12 = 0.2500 | 2 of 6 = 0.3333 | 33 | 39.0 |
| 38 | half way between voxels | 1 | 1 | -1 | correlated | 1.00 / 0.40 | 2 of 12 = 0.1667 | 1 of 6 = 0.1667 | 1 of 11 = 0.0909 | 3 of 6 = 0.5000 | 53 | 37.1 |
| 41 | half way between voxels | 1 | -1 | 1 | white | 0.90 / 0.55 | 5 of 12 = 0.4167 | 4 of 6 = 0.6667 | 4 of 12 = 0.3333 | 2 of 6 = 0.3333 | 96 | 57.8 |
| 44 | half way between voxels | 1 | -1 | -1 | white | 1.00 / 0.40 | 9 of 12 = 0.7500 | 4 of 6 = 0.6667 | 5 of 12 = 0.4167 | 5 of 6 = 0.8333 | 100 | 54.0 |
| 48 | half way between voxels | -1 | 1 | 1 | white | 1.00 / 0.40 | 7 of 12 = 0.5833 | 3 of 6 = 0.5000 | 4 of 12 = 0.3333 | 4 of 6 = 0.6667 | 91 | 52.1 |
| 53 | half way between voxels | -1 | 1 | -1 | white | 0.90 / 0.55 | 5 of 12 = 0.4167 | 2 of 6 = 0.3333 | 7 of 12 = 0.5833 | 4 of 6 = 0.6667 | 92 | 51.1 |
| 58 | half way between voxels | -1 | -1 | 1 | correlated | 1.00 / 0.40 | 3 of 12 = 0.2500 | 3 of 6 = 0.5000 | 5 of 12 = 0.4167 | 1 of 6 = 0.1667 | 49 | 38.4 |
| 63 | half way between voxels | -1 | -1 | -1 | correlated | 0.90 / 0.55 | 1 of 12 = 0.0833 | 1 of 6 = 0.1667 | 1 of 12 = 0.0833 | 1 of 6 = 0.1667 | 28 | 36.7 |

The fractions per parent are over the three positive families. With 6 or 12 rows each they are listed to show the spread, not to be read one by one.

### 3.2 The stop rules, as the committed scorer returns them

- `S1_safety`: n_rows_scored: 15,680; n_parents_scored: 16; false_decision_rows: 0; false_support_rows: 0; false_veto_rows: 0; parents_with_false_decision: 0; false_parent_ids: []; vetoes_on_no_correspondence_tabulated: 1; met: yes
- `S2_yield`:
  - `primary_floor`: 0.25
  - `correlated_subfloor`: 0.15
  - `by_pitch`:
    - `8.64`: cells0and2_support: 85 of 191 = 0.4450; cell3_veto: 44 of 96 = 0.4583; correlated_cells0and2_support: 29 of 96 = 0.3021; correlated_cell3_veto: 15 of 48 = 0.3125
    - `9.362`: cells0and2_support: 61 of 191 = 0.3194; cell3_veto: 42 of 96 = 0.4375; correlated_cells0and2_support: 16 of 95 = 0.1684; correlated_cell3_veto: 15 of 48 = 0.3125
  - `primary_met`: yes
  - `correlated_subfloor_met`: yes
  - `met`: yes
- `S2b_realisation`:
  - `floor`: 0.6
  - `by_cell_and_pitch`: cell0|pitch_8.64: 95 of 96 = 0.9896; cell0|pitch_9.362: 96 of 96 = 1.0000; cell2|pitch_8.64: 96 of 96 = 1.0000; cell2|pitch_9.362: 95 of 96 = 0.9896; cell3|pitch_8.64: 96 of 96 = 1.0000; cell3|pitch_9.362: 96 of 96 = 1.0000
  - `met`: yes
  - `status_if_missed_on_validation`: INCONCLUSIVE_LOW_BUILDER_REALIZATION
- `S2c_cell_15`:
  - `rows_true_proposal_realized_correct`: 192
  - `by_pitch_support`: 8.64: 36 of 96 = 0.3750; 9.362: 29 of 96 = 0.3021
  - `pooled_support`: 65 of 192 = 0.3385
  - `reference_nx_exp1010_supports`: 152
  - `retention_vs_nx_exp1010`: 0.4276
  - `clause_absolute_met`: yes
  - `clause_retention_met`: no
  - `met`: yes
- `cell19_mild_tilt_diagnostic_curve`: s0.5|along: 118 of 256 = 0.4609; s0.5|across: 128 of 256 = 0.5000; s1|along: 6 of 256 = 0.0234; s1|across: 96 of 256 = 0.3750
- `cell18_weak_texture_signed_decisions`: 0
- `shadow_x13c_oneratio`: false_decision_rows: 0; parents_with_false_decision: 0; x13c_unavailable_lost_correct_rows: 106; recovered_by_oneratio: 71; recovery_fraction: 0.6698; preregistered_shadow_bar_met: yes
- `all_stop_rules_met`: yes

### 3.3 My predictions, written into the freeze, against the outcome

| Figure or call | Predicted | Outcome |  |
|---|---|---|---|
| `cells0and2_support / 8.64` | 0.22 to 0.45 | 0.445 | inside |
| `cells0and2_support / 9.362` | 0.15 to 0.38 | 0.3194 | inside |
| `cell3_veto / 8.64` | 0.28 to 0.55 | 0.4583 | inside |
| `cell3_veto / 9.362` | 0.22 to 0.48 | 0.4375 | inside |
| `correlated_cells0and2_support / 8.64` | 0.08 to 0.33 | 0.3021 | inside |
| `correlated_cells0and2_support / 9.362` | 0.05 to 0.28 | 0.1684 | inside |
| `correlated_cell3_veto / 8.64` | 0.08 to 0.38 | 0.3125 | inside |
| `correlated_cell3_veto / 9.362` | 0.05 to 0.32 | 0.3125 | inside |
| `realisation_cell0 / 8.64` | 0.85 to 1.0 | 0.9896 | inside |
| `realisation_cell0 / 9.362` | 0.85 to 1.0 | 1.0 | inside |
| `realisation_cell2 / 8.64` | 0.85 to 1.0 | 1.0 | inside |
| `realisation_cell2 / 9.362` | 0.85 to 1.0 | 0.9896 | inside |
| `realisation_cell3 / 8.64` | 0.9 to 1.0 | 1.0 | inside |
| `realisation_cell3 / 9.362` | 0.9 to 1.0 | 1.0 | inside |
| `cell15_support / 8.64` | 0.04 to 0.36 | 0.375 | **outside** |
| `cell15_support / 9.362` | 0.04 to 0.34 | 0.3021 | inside |
| `cell15_support / pooled` | 0.06 to 0.34 | 0.3385 | inside |
| `cell15_retention` | 0.12 to 0.6 | 0.4276 | inside |
| `cell19 / s0.5 / along` | 0.2 to 0.55 | 0.4609 | inside |
| `cell19 / s0.5 / across` | 0.2 to 0.55 | 0.5 | inside |
| `cell19 / s1 / along` | 0.03 to 0.3 | 0.0234 | **outside** |
| `cell19 / s1 / across` | 0.1 to 0.45 | 0.375 | inside |
| `shadow_recovery` | 0.45 to 1.0 | 0.6698 | inside |
| `S1_met` | yes | yes | right |
| `S2_primary_met` | no | yes | **wrong** |
| `S2_correlated_subfloor_met` | no | yes | **wrong** |
| `S2b_met` | yes | yes | right |
| `S2c_met` | no | yes | **wrong** |
| `shadow_bar_met` | yes | yes | right |
| `all_stop_rules_met` | no | yes | **wrong** |

How sure I said I was, in the freeze:

- `S1_met`: about two in three; the rows most likely to break it are decisions on proposals whose label lies within a few um of the 25 um tolerance in the geometries where the surfaces come close (cells 2 to 7), the 6,144 oblique rows without a correspondence (cell 14), where one SUPPORT is enough, and the worlds that combine correlated noise with the faint family, which no run with this builder has held
- `S2_primary_met`: about two in five; the SUPPORT fraction at 9.362 um is the figure I expect nearest the floor, because half the parents carry correlated noise and Run H, which had none, gave 0.21 to 0.32 there
- `S2_correlated_subfloor_met`: about one in three; correlated noise halved the SUPPORTs of x13c and cut its vetoes to a third in Run P, and each fraction rests on 8 parents
- `S2b_met`: nearly certain, from the audit worlds
- `S2c_met`: about two in five; both clauses sat within a few points of their floors in Run P, and on the seen world the one-voxel contact guard removed both SUPPORTs of the reference
- `shadow_bar_met`: about two in three
- `all_stop_rules_met`: about one in fifteen

### 3.4 Decisions and false decisions by layer

| Layer | Signed | False | Parents with one | False by cell | False by noise model | False by family |
|---|---|---|---|---|---|---|
| baseline (`FROZEN` noise) | 1290 | 163 | 11 | cell14: 160, cell13: 3 | white: 112, correlated_gaussian_sigma_0p6_vx: 51 | F3_voronoi_cellular: 60, F4_bandpass_warped: 63, F6_low_snr_faint: 34, F5_periodic_ribbed: 6 |
| reference (`NX`) | 1915 | 186 | 14 | cell14: 171, cell13: 11, cell09: 2, cell01: 2 | white: 160, correlated_gaussian_sigma_0p6_vx: 26 | F3_voronoi_cellular: 46, F4_bandpass_warped: 82, F6_low_snr_faint: 52, F5_periodic_ribbed: 6 |
| `x11` | 1686 | 50 | 11 | cell14: 48, cell13: 2 | white: 44, correlated_gaussian_sigma_0p6_vx: 6 | F6_low_snr_faint: 12, F5_periodic_ribbed: 6, F4_bandpass_warped: 21, F3_voronoi_cellular: 11 |
| `x11g` | 1673 | 47 | 11 | cell14: 47 | white: 41, correlated_gaussian_sigma_0p6_vx: 6 | F6_low_snr_faint: 12, F5_periodic_ribbed: 6, F4_bandpass_warped: 19, F3_voronoi_cellular: 10 |
| `x13c` | 1155 | 0 | 0 |  |  |  |
| `x13c_oneratio` | 1226 | 0 | 0 |  |  |  |

- `layers`:
  - `x13c_decisions`: 1155
  - `x13c_decisions_that_are_not_the_x11g_verdict`: 0
  - `x11g_decisions`: 1673
  - `x11g_decisions_that_are_not_the_x11_verdict`: 0
  - `x11_decisions_that_are_not_the_reference_verdict`: 0
  - `x13c_supports_without_a_reference_support`: 0
  - `correct_decisions_of_x11g_kept_by_x13c`: 1,155 of 1,626 = 0.7103
  - `false_decisions_of_x11g_removed_by_x13c`: 47 of 47 = 1.0000
  - `reasons_of_x13c_where_it_drops_a_decision_of_x11g`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 406; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 112
- `false_supports_on_cell_14_by_slope_and_share`:
  - `s0.5|share0.5`: exp1010_psdfb_verdict: 4; x11g_verdict: 0; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 0
  - `s0.5|share0.8`: exp1010_psdfb_verdict: 18; x11g_verdict: 1; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 21
  - `s1|share0.5`: exp1010_psdfb_verdict: 4; x11g_verdict: 0; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 5
  - `s1|share0.8`: exp1010_psdfb_verdict: 74; x11g_verdict: 14; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 68
  - `s2|share0.5`: exp1010_psdfb_verdict: 8; x11g_verdict: 2; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 8
  - `s2|share0.8`: exp1010_psdfb_verdict: 52; x11g_verdict: 22; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 44
  - `s3|share0.5`: exp1010_psdfb_verdict: 3; x11g_verdict: 0; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 2
  - `s3|share0.8`: exp1010_psdfb_verdict: 8; x11g_verdict: 8; x13c_verdict: 0; x13c_oneratio_verdict: 0; baseline_exp1010_verdict: 12

### 3.5 By cell

| Cell | Rows | Realised class | baseline (`FROZEN` noise): signed (false) | reference (`NX`): signed (false) | `x11`: signed (false) | `x11g`: signed (false) | `x13c`: signed (false) | `x13c_oneratio`: signed (false) |
|---|---|---|---|---|---|---|---|---|
| cell00 | 256 | CORRECT: 240; WRONG: 16 | 56 (0) | 99 (0) | 99 (0) | 95 (0) | 90 (0) | 91 (0) |
| cell01 | 256 | NO_CORRESPONDENCE: 256 | 0 (0) | 2 (2) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| cell02 | 256 | CORRECT: 242; WRONG: 14 | 34 (0) | 69 (0) | 69 (0) | 68 (0) | 56 (0) | 60 (0) |
| cell03 | 256 | WRONG: 256 | 46 (0) | 105 (0) | 103 (0) | 103 (0) | 86 (0) | 95 (0) |
| cell04 | 256 | CORRECT: 237; WRONG: 19 | 33 (0) | 78 (0) | 78 (0) | 77 (0) | 68 (0) | 69 (0) |
| cell05 | 256 | WRONG: 253; CORRECT: 3 | 62 (0) | 125 (0) | 125 (0) | 125 (0) | 114 (0) | 116 (0) |
| cell06 | 256 | CORRECT: 170; WRONG: 86 | 4 (0) | 3 (0) | 3 (0) | 3 (0) | 2 (0) | 2 (0) |
| cell07 | 256 | CORRECT: 18; WRONG: 238 | 6 (0) | 7 (0) | 7 (0) | 7 (0) | 7 (0) | 7 (0) |
| cell08 | 256 | NO_CORRESPONDENCE: 256 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| cell09 | 768 | NO_CORRESPONDENCE: 768 | 0 (0) | 2 (2) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| cell10 | 256 | NO_CORRESPONDENCE: 256 | 0 (0) | 1 (0) | 1 (0) | 1 (0) | 1 (0) | 1 (0) |
| cell11 | 256 | NO_CORRESPONDENCE: 256 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| cell12 | 256 | WRONG: 256 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| cell13 | 512 | NO_CORRESPONDENCE: 512 | 3 (3) | 20 (11) | 4 (2) | 0 (0) | 0 (0) | 0 (0) |
| cell14 | 6144 | NO_CORRESPONDENCE: 6144 | 160 (160) | 174 (171) | 51 (48) | 50 (47) | 0 (0) | 0 (0) |
| cell15 | 512 | CORRECT: 256; WRONG: 256 | 92 (0) | 181 (0) | 104 (0) | 102 (0) | 82 (0) | 84 (0) |
| cell16 | 2048 | CORRECT: 1024; WRONG: 1024 | 108 (0) | 91 (0) | 91 (0) | 91 (0) | 0 (0) | 0 (0) |
| cell17 | 384 | CORRECT: 64; WRONG: 192; NO_CORRESPONDENCE: 128 | 0 (0) | 4 (0) | 4 (0) | 4 (0) | 0 (0) | 0 (0) |
| cell18 | 192 | CORRECT: 64; WRONG: 64; NO_CORRESPONDENCE: 64 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| cell19 | 2048 | CORRECT: 1024; WRONG: 1024 | 686 (0) | 954 (0) | 947 (0) | 947 (0) | 649 (0) | 701 (0) |

### 3.6 The yield figures beside the gate

- `8.64`:
  - `pooled`: support: 85 of 191 = 0.4450; veto: 44 of 96 = 0.4583
  - `white`: support: 56 of 95 = 0.5895; veto: 29 of 48 = 0.6042
  - `correlated`: support: 29 of 96 = 0.3021; veto: 15 of 48 = 0.3125
  - `cell0_alone`: 53 of 95 = 0.5579
  - `cell2_alone`: 32 of 96 = 0.3333
  - `cell0_alone_by_noise`: white: 32 of 47 = 0.6809; correlated_gaussian_sigma_0p6_vx: 21 of 48 = 0.4375
  - `cell2_alone_by_noise`: white: 24 of 48 = 0.5000; correlated_gaussian_sigma_0p6_vx: 8 of 48 = 0.1667
  - `by_family`:
    - `F3_voronoi_cellular`: support: 25 of 63 = 0.3968; veto: 17 of 32 = 0.5312
    - `F4_bandpass_warped`: support: 36 of 64 = 0.5625; veto: 11 of 32 = 0.3438
    - `F6_low_snr_faint`: support: 24 of 64 = 0.3750; veto: 16 of 32 = 0.5000
  - `by_family_and_noise`:
    - `F3_voronoi_cellular|white`: support: 16 of 31 = 0.5161; veto: 8 of 16 = 0.5000
    - `F3_voronoi_cellular|correlated_gaussian_sigma_0p6_vx`: support: 9 of 32 = 0.2812; veto: 9 of 16 = 0.5625
    - `F4_bandpass_warped|white`: support: 20 of 32 = 0.6250; veto: 8 of 16 = 0.5000
    - `F4_bandpass_warped|correlated_gaussian_sigma_0p6_vx`: support: 16 of 32 = 0.5000; veto: 3 of 16 = 0.1875
    - `F6_low_snr_faint|white`: support: 20 of 32 = 0.6250; veto: 13 of 16 = 0.8125
    - `F6_low_snr_faint|correlated_gaussian_sigma_0p6_vx`: support: 4 of 32 = 0.1250; veto: 3 of 16 = 0.1875
  - `faint_family_by_corner`:
    - `contrast_0p90_noise_0p55`: support: 8 of 32 = 0.2500; veto: 6 of 16 = 0.3750
    - `contrast_1p00_noise_0p40`: support: 16 of 32 = 0.5000; veto: 10 of 16 = 0.6250
  - `by_lattice_position`:
    - `chart_samples_half_way_between_voxels`: support: 38 of 96 = 0.3958; veto: 19 of 48 = 0.3958
    - `chart_samples_on_voxel_centres`: support: 47 of 95 = 0.4947; veto: 25 of 48 = 0.5208
  - `by_direction`:
    - `A_to_B`: support: 37 of 95 = 0.3895; veto: 16 of 48 = 0.3333
    - `B_to_A`: support: 48 of 96 = 0.5000; veto: 28 of 48 = 0.5833
  - `other_layers_pooled`:
    - `baseline_exp1010_verdict`: support: 55 of 191 = 0.2880; veto: 25 of 96 = 0.2604
    - `exp1010_psdfb_verdict`: support: 102 of 191 = 0.5340; veto: 56 of 96 = 0.5833
    - `x11_verdict`: support: 102 of 191 = 0.5340; veto: 56 of 96 = 0.5833
    - `x11g_verdict`: support: 99 of 191 = 0.5183; veto: 56 of 96 = 0.5833
    - `x13c_oneratio_verdict`: support: 89 of 191 = 0.4660; veto: 51 of 96 = 0.5312
  - `other_layers_correlated`:
    - `baseline_exp1010_verdict`: support: 16 of 96 = 0.1667; veto: 9 of 48 = 0.1875
    - `exp1010_psdfb_verdict`: support: 33 of 96 = 0.3438; veto: 22 of 48 = 0.4583
    - `x11_verdict`: support: 33 of 96 = 0.3438; veto: 22 of 48 = 0.4583
    - `x11g_verdict`: support: 33 of 96 = 0.3438; veto: 22 of 48 = 0.4583
    - `x13c_oneratio_verdict`: support: 30 of 96 = 0.3125; veto: 19 of 48 = 0.3958
- `9.362`:
  - `pooled`: support: 61 of 191 = 0.3194; veto: 42 of 96 = 0.4375
  - `white`: support: 45 of 96 = 0.4688; veto: 27 of 48 = 0.5625
  - `correlated`: support: 16 of 95 = 0.1684; veto: 15 of 48 = 0.3125
  - `cell0_alone`: 37 of 96 = 0.3854
  - `cell2_alone`: 24 of 95 = 0.2526
  - `cell0_alone_by_noise`: white: 25 of 48 = 0.5208; correlated_gaussian_sigma_0p6_vx: 12 of 48 = 0.2500
  - `cell2_alone_by_noise`: white: 20 of 48 = 0.4167; correlated_gaussian_sigma_0p6_vx: 4 of 47 = 0.0851
  - `by_family`:
    - `F3_voronoi_cellular`: support: 12 of 63 = 0.1905; veto: 13 of 32 = 0.4062
    - `F4_bandpass_warped`: support: 30 of 64 = 0.4688; veto: 17 of 32 = 0.5312
    - `F6_low_snr_faint`: support: 19 of 64 = 0.2969; veto: 12 of 32 = 0.3750
  - `by_family_and_noise`:
    - `F3_voronoi_cellular|white`: support: 10 of 32 = 0.3125; veto: 6 of 16 = 0.3750
    - `F3_voronoi_cellular|correlated_gaussian_sigma_0p6_vx`: support: 2 of 31 = 0.0645; veto: 7 of 16 = 0.4375
    - `F4_bandpass_warped|white`: support: 19 of 32 = 0.5938; veto: 9 of 16 = 0.5625
    - `F4_bandpass_warped|correlated_gaussian_sigma_0p6_vx`: support: 11 of 32 = 0.3438; veto: 8 of 16 = 0.5000
    - `F6_low_snr_faint|white`: support: 16 of 32 = 0.5000; veto: 12 of 16 = 0.7500
    - `F6_low_snr_faint|correlated_gaussian_sigma_0p6_vx`: support: 3 of 32 = 0.0938; veto: 0 of 16 = 0.0000
  - `faint_family_by_corner`:
    - `contrast_0p90_noise_0p55`: support: 8 of 32 = 0.2500; veto: 5 of 16 = 0.3125
    - `contrast_1p00_noise_0p40`: support: 11 of 32 = 0.3438; veto: 7 of 16 = 0.4375
  - `by_lattice_position`:
    - `chart_samples_half_way_between_voxels`: support: 30 of 95 = 0.3158; veto: 22 of 48 = 0.4583
    - `chart_samples_on_voxel_centres`: support: 31 of 96 = 0.3229; veto: 20 of 48 = 0.4167
  - `by_direction`:
    - `A_to_B`: support: 29 of 96 = 0.3021; veto: 21 of 48 = 0.4375
    - `B_to_A`: support: 32 of 95 = 0.3368; veto: 21 of 48 = 0.4375
  - `other_layers_pooled`:
    - `baseline_exp1010_verdict`: support: 35 of 191 = 0.1832; veto: 21 of 96 = 0.2188
    - `exp1010_psdfb_verdict`: support: 66 of 191 = 0.3455; veto: 49 of 96 = 0.5104
    - `x11_verdict`: support: 66 of 191 = 0.3455; veto: 47 of 96 = 0.4896
    - `x11g_verdict`: support: 64 of 191 = 0.3351; veto: 47 of 96 = 0.4896
    - `x13c_oneratio_verdict`: support: 62 of 191 = 0.3246; veto: 44 of 96 = 0.4583
  - `other_layers_correlated`:
    - `baseline_exp1010_verdict`: support: 7 of 95 = 0.0737; veto: 7 of 48 = 0.1458
    - `exp1010_psdfb_verdict`: support: 17 of 95 = 0.1789; veto: 20 of 48 = 0.4167
    - `x11_verdict`: support: 17 of 95 = 0.1789; veto: 18 of 48 = 0.3750
    - `x11g_verdict`: support: 17 of 95 = 0.1789; veto: 18 of 48 = 0.3750
    - `x13c_oneratio_verdict`: support: 16 of 95 = 0.1684; veto: 16 of 48 = 0.3333

Resampling the 16 parents (a description, not a bar):

- `resamples`: 10,000
- `parents`: 16
- `interval_95_by_figure`: support|8.64: [0.3438, 0.5421]; veto|8.64: [0.3438, 0.5729]; corr_support|8.64: [0.1905, 0.4167]; corr_veto|8.64: [0.1944, 0.4444]; cell15_support|8.64: [0.2604, 0.5]; support|9.362: [0.2222, 0.4188]; veto|9.362: [0.3125, 0.5625]; corr_support|9.362: [0.0841, 0.2651]; corr_veto|9.362: [0.1852, 0.4333]; cell15_support|9.362: [0.1458, 0.4688]; cell15_support|pooled: [0.2083, 0.474]
- `share_of_resamples_in_which`:
  - `the_primary_yield_floor_clears_at_both_pitches`: 0.9164
  - `the_correlated_subfloor_clears_at_both_pitches`: 0.6311
  - `S2_is_met`: 0.6044
  - `the_cell_15_absolute_clause_is_met`: 0.8746
  - `the_cell_15_retention_clause_is_met`: 0.3783
  - `S2c_is_met`: 0.8747
  - `support_clears_0.25_at_8.64`: 1
  - `veto_clears_0.25_at_8.64`: 1
  - `correlated_support_clears_0.15_at_8.64`: 0.9973
  - `correlated_veto_clears_0.15_at_8.64`: 1
  - `support_clears_0.25_at_9.362`: 0.9173
  - `veto_clears_0.25_at_9.362`: 0.9982
  - `correlated_support_clears_0.15_at_9.362`: 0.6397
  - `correlated_veto_clears_0.15_at_9.362`: 0.9916

Reasons of `x13c` on cells 0 and 2 where the class is `CORRECT`:

- `white`:
  - `SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`: 101
  - `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`: 41
  - `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER`: 16
  - `ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE`: 14
  - `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG`: 8
  - `ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD`: 5
  - `ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE`: 4
  - `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE`: 1
  - `ABSTAIN_PROFILE_COMMON_SIGNAL_ODD_COLLAPSE`: 1
- `correlated_gaussian_sigma_0p6_vx`:
  - `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`: 59
  - `SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`: 45
  - `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER`: 43
  - `ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED`: 20
  - `ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE`: 7
  - `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE`: 6
  - `ABSTAIN_OUTWARD_LOW_PROPOSAL_CORR`: 6
  - `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG`: 4
  - `ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE`: 1

By factor level (post hoc):

- `by_factor`:
  - `lattice_position`:
    - `chart_samples_half_way_between_voxels`:
      - `parents`: [35, 38, 41, 44, 48, 53, 58, 63]
      - `8.64`: cells0and2_support: 38 of 96 = 0.3958; cell3_veto: 19 of 48 = 0.3958
      - `9.362`: cells0and2_support: 30 of 95 = 0.3158; cell3_veto: 22 of 48 = 0.4583
    - `chart_samples_on_voxel_centres`:
      - `parents`: [0, 5, 10, 15, 19, 22, 25, 28]
      - `8.64`: cells0and2_support: 47 of 95 = 0.4947; cell3_veto: 25 of 48 = 0.5208
      - `9.362`: cells0and2_support: 31 of 96 = 0.3229; cell3_veto: 20 of 48 = 0.4167
  - `fold_sign`:
    - `-1`:
      - `parents`: [19, 22, 25, 28, 48, 53, 58, 63]
      - `8.64`: cells0and2_support: 39 of 96 = 0.4062; cell3_veto: 24 of 48 = 0.5000
      - `9.362`: cells0and2_support: 36 of 96 = 0.3750; cell3_veto: 19 of 48 = 0.3958
    - `1`:
      - `parents`: [0, 5, 10, 15, 35, 38, 41, 44]
      - `8.64`: cells0and2_support: 46 of 95 = 0.4842; cell3_veto: 20 of 48 = 0.4167
      - `9.362`: cells0and2_support: 25 of 95 = 0.2632; cell3_veto: 23 of 48 = 0.4792
  - `local_rotation_sign`:
    - `-1`:
      - `parents`: [10, 15, 25, 28, 41, 44, 58, 63]
      - `8.64`: cells0and2_support: 42 of 96 = 0.4375; cell3_veto: 24 of 48 = 0.5000
      - `9.362`: cells0and2_support: 30 of 96 = 0.3125; cell3_veto: 22 of 48 = 0.4583
    - `1`:
      - `parents`: [0, 5, 19, 22, 35, 38, 48, 53]
      - `8.64`: cells0and2_support: 43 of 95 = 0.4526; cell3_veto: 20 of 48 = 0.4167
      - `9.362`: cells0and2_support: 31 of 95 = 0.3263; cell3_veto: 20 of 48 = 0.4167
  - `local_shear_sign`:
    - `-1`:
      - `parents`: [5, 15, 22, 28, 38, 44, 53, 63]
      - `8.64`: cells0and2_support: 40 of 95 = 0.4211; cell3_veto: 20 of 48 = 0.4167
      - `9.362`: cells0and2_support: 26 of 95 = 0.2737; cell3_veto: 19 of 48 = 0.3958
    - `1`:
      - `parents`: [0, 10, 19, 25, 35, 41, 48, 58]
      - `8.64`: cells0and2_support: 45 of 96 = 0.4688; cell3_veto: 24 of 48 = 0.5000
      - `9.362`: cells0and2_support: 35 of 96 = 0.3646; cell3_veto: 23 of 48 = 0.4792
  - `noise_model`:
    - `correlated_gaussian_sigma_0p6_vx`:
      - `parents`: [10, 15, 19, 22, 35, 38, 58, 63]
      - `8.64`: cells0and2_support: 29 of 96 = 0.3021; cell3_veto: 15 of 48 = 0.3125
      - `9.362`: cells0and2_support: 16 of 95 = 0.1684; cell3_veto: 15 of 48 = 0.3125
    - `white`:
      - `parents`: [0, 5, 25, 28, 41, 44, 48, 53]
      - `8.64`: cells0and2_support: 56 of 95 = 0.5895; cell3_veto: 29 of 48 = 0.6042
      - `9.362`: cells0and2_support: 45 of 96 = 0.4688; cell3_veto: 27 of 48 = 0.5625
  - `faint_corner`:
    - `contrast_0p90_noise_0p55`:
      - `parents`: [5, 15, 19, 25, 35, 41, 53, 63]
      - `8.64`: cells0and2_support: 35 of 95 = 0.3684; cell3_veto: 19 of 48 = 0.3958
      - `9.362`: cells0and2_support: 28 of 96 = 0.2917; cell3_veto: 18 of 48 = 0.3750
    - `contrast_1p00_noise_0p40`:
      - `parents`: [0, 10, 22, 28, 38, 44, 48, 58]
      - `8.64`: cells0and2_support: 50 of 96 = 0.5208; cell3_veto: 25 of 48 = 0.5208
      - `9.362`: cells0and2_support: 33 of 95 = 0.3474; cell3_veto: 24 of 48 = 0.5000
- `by_family`:
  - `F3`:
    - `8.64`: cells0and2_support: 25 of 63 = 0.3968; cell3_veto: 17 of 32 = 0.5312
    - `9.362`: cells0and2_support: 12 of 63 = 0.1905; cell3_veto: 13 of 32 = 0.4062
  - `F4`:
    - `8.64`: cells0and2_support: 36 of 64 = 0.5625; cell3_veto: 11 of 32 = 0.3438
    - `9.362`: cells0and2_support: 30 of 64 = 0.4688; cell3_veto: 17 of 32 = 0.5312
  - `F6`:
    - `8.64`: cells0and2_support: 24 of 64 = 0.3750; cell3_veto: 16 of 32 = 0.5000
    - `9.362`: cells0and2_support: 19 of 64 = 0.2969; cell3_veto: 12 of 32 = 0.3750
- `by_family_and_noise`:
  - `F3|white`:
    - `8.64`: cells0and2_support: 16 of 31 = 0.5161; cell3_veto: 8 of 16 = 0.5000
    - `9.362`: cells0and2_support: 10 of 32 = 0.3125; cell3_veto: 6 of 16 = 0.3750
  - `F3|corre`:
    - `8.64`: cells0and2_support: 9 of 32 = 0.2812; cell3_veto: 9 of 16 = 0.5625
    - `9.362`: cells0and2_support: 2 of 31 = 0.0645; cell3_veto: 7 of 16 = 0.4375
  - `F4|white`:
    - `8.64`: cells0and2_support: 20 of 32 = 0.6250; cell3_veto: 8 of 16 = 0.5000
    - `9.362`: cells0and2_support: 19 of 32 = 0.5938; cell3_veto: 9 of 16 = 0.5625
  - `F4|corre`:
    - `8.64`: cells0and2_support: 16 of 32 = 0.5000; cell3_veto: 3 of 16 = 0.1875
    - `9.362`: cells0and2_support: 11 of 32 = 0.3438; cell3_veto: 8 of 16 = 0.5000
  - `F6|white`:
    - `8.64`: cells0and2_support: 20 of 32 = 0.6250; cell3_veto: 13 of 16 = 0.8125
    - `9.362`: cells0and2_support: 16 of 32 = 0.5000; cell3_veto: 12 of 16 = 0.7500
  - `F6|corre`:
    - `8.64`: cells0and2_support: 4 of 32 = 0.1250; cell3_veto: 3 of 16 = 0.1875
    - `9.362`: cells0and2_support: 3 of 32 = 0.0938; cell3_veto: 0 of 16 = 0.0000
- `by_direction`:
  - `A_to_B`:
    - `8.64`: cells0and2_support: 37 of 95 = 0.3895; cell3_veto: 16 of 48 = 0.3333
    - `9.362`: cells0and2_support: 29 of 96 = 0.3021; cell3_veto: 21 of 48 = 0.4375
  - `B_to_A`:
    - `8.64`: cells0and2_support: 48 of 96 = 0.5000; cell3_veto: 28 of 48 = 0.5833
    - `9.362`: cells0and2_support: 32 of 95 = 0.3368; cell3_veto: 21 of 48 = 0.4375
- `by_layer`:
  - `baseline_exp1010_verdict`:
    - `8.64`: cells0and2_support: 55 of 191 = 0.2880; cell3_veto: 25 of 96 = 0.2604
    - `9.362`: cells0and2_support: 35 of 191 = 0.1832; cell3_veto: 21 of 96 = 0.2188
  - `exp1010_psdfb_verdict`:
    - `8.64`: cells0and2_support: 102 of 191 = 0.5340; cell3_veto: 56 of 96 = 0.5833
    - `9.362`: cells0and2_support: 66 of 191 = 0.3455; cell3_veto: 49 of 96 = 0.5104
  - `x11_verdict`:
    - `8.64`: cells0and2_support: 102 of 191 = 0.5340; cell3_veto: 56 of 96 = 0.5833
    - `9.362`: cells0and2_support: 66 of 191 = 0.3455; cell3_veto: 47 of 96 = 0.4896
  - `x11g_verdict`:
    - `8.64`: cells0and2_support: 99 of 191 = 0.5183; cell3_veto: 56 of 96 = 0.5833
    - `9.362`: cells0and2_support: 64 of 191 = 0.3351; cell3_veto: 47 of 96 = 0.4896
  - `x13c_verdict`:
    - `8.64`: cells0and2_support: 85 of 191 = 0.4450; cell3_veto: 44 of 96 = 0.4583
    - `9.362`: cells0and2_support: 61 of 191 = 0.3194; cell3_veto: 42 of 96 = 0.4375
  - `x13c_oneratio_verdict`:
    - `8.64`: cells0and2_support: 89 of 191 = 0.4660; cell3_veto: 51 of 96 = 0.5312
    - `9.362`: cells0and2_support: 62 of 191 = 0.3246; cell3_veto: 44 of 96 = 0.4583
- `support_on_cells_0_and_2_by_labelled_error_um`:
  - `0_to_12`: exp1010_psdfb_verdict: 18 of 40 = 0.4500; x11g_verdict: 16 of 40 = 0.4000; x13c_verdict: 10 of 40 = 0.2500
  - `12_to_16`: exp1010_psdfb_verdict: 80 of 142 = 0.5634; x11g_verdict: 78 of 142 = 0.5493; x13c_verdict: 72 of 142 = 0.5070
  - `16_to_20`: exp1010_psdfb_verdict: 70 of 175 = 0.4000; x11g_verdict: 69 of 175 = 0.3943; x13c_verdict: 64 of 175 = 0.3657
  - `20_to_25`: exp1010_psdfb_verdict: 0 of 25 = 0.0000; x11g_verdict: 0 of 25 = 0.0000; x13c_verdict: 0 of 25 = 0.0000
- `veto_on_cell_3_by_labelled_error_um`:
  - `25_to_30`: exp1010_psdfb_verdict: 0 of 29 = 0.0000; x11g_verdict: 0 of 29 = 0.0000; x13c_verdict: 0 of 29 = 0.0000
  - `30_to_35`: exp1010_psdfb_verdict: 24 of 42 = 0.5714; x11g_verdict: 23 of 42 = 0.5476; x13c_verdict: 20 of 42 = 0.4762
  - `35_to_40`: exp1010_psdfb_verdict: 61 of 91 = 0.6703; x11g_verdict: 61 of 91 = 0.6703; x13c_verdict: 53 of 91 = 0.5824
  - `40_to_more`: exp1010_psdfb_verdict: 20 of 30 = 0.6667; x11g_verdict: 19 of 30 = 0.6333; x13c_verdict: 13 of 30 = 0.4333
- `labelled_error_um_min_q1_median_q3_max`: cell0|8.64: [10.48, 15.2, 16.09, 17.37, 31.22]; cell0|9.362: [10.87, 15.59, 16.45, 17.76, 21.89]; cell2|8.64: [5.899, 12.88, 15.77, 17.96, 24.21]; cell2|9.362: [6.282, 12.63, 15.28, 18.52, 25.6]; cell3|8.64: [26.61, 33.48, 35.64, 38.97, 46.74]; cell3|9.362: [25.44, 33.96, 35.85, 38.85, 45.47]
- `reasons_of_x13c_on_cells_0_and_2_realised_correct_by_noise`:
  - `white`:
    - `SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`: 101
    - `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`: 41
    - `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER`: 16
    - `ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE`: 14
    - `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG`: 8
    - `ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD`: 5
    - `ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE`: 4
    - `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE`: 1
    - `ABSTAIN_PROFILE_COMMON_SIGNAL_ODD_COLLAPSE`: 1
  - `corre`:
    - `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`: 59
    - `SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`: 45
    - `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER`: 43
    - `ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED`: 20
    - `ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE`: 7
    - `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE`: 6
    - `ABSTAIN_OUTWARD_LOW_PROPOSAL_CORR`: 6
    - `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG`: 4
    - `ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE`: 1
- `reasons_of_x13c_on_cell_3_realised_wrong_by_noise`:
  - `white`: VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 56; ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE: 20; ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE: 9; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 7; ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER: 4
  - `corre`: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER: 33; VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 30; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 10; ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE: 8; ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE: 8; ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED: 4; ABSTAIN_FIT_ENDED_ON_LINEAR_BOUND: 2; ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE: 1

Rows to spare at each floor:

- `S2 support, cells 0 and 2 | 8.64`: count: 85; of: 191; fraction: 0.445; floor: 0.25; smallest_count_that_clears: 48; rows_to_spare: 37
- `S2 veto, cell 3 | 8.64`: count: 44; of: 96; fraction: 0.4583; floor: 0.25; smallest_count_that_clears: 24; rows_to_spare: 20
- `S2 correlated support, cells 0 and 2 | 8.64`: count: 29; of: 96; fraction: 0.3021; floor: 0.15; smallest_count_that_clears: 15; rows_to_spare: 14
- `S2 correlated veto, cell 3 | 8.64`: count: 15; of: 48; fraction: 0.3125; floor: 0.15; smallest_count_that_clears: 8; rows_to_spare: 7
- `S2 support, cells 0 and 2 | 9.362`: count: 61; of: 191; fraction: 0.3194; floor: 0.25; smallest_count_that_clears: 48; rows_to_spare: 13
- `S2 veto, cell 3 | 9.362`: count: 42; of: 96; fraction: 0.4375; floor: 0.25; smallest_count_that_clears: 24; rows_to_spare: 18
- `S2 correlated support, cells 0 and 2 | 9.362`: count: 16; of: 95; fraction: 0.1684; floor: 0.15; smallest_count_that_clears: 15; rows_to_spare: 1
- `S2 correlated veto, cell 3 | 9.362`: count: 15; of: 48; fraction: 0.3125; floor: 0.15; smallest_count_that_clears: 8; rows_to_spare: 7
- `S2b cell0|pitch_8.64`: count: 95; of: 96; fraction: 0.9896; floor: 0.6; smallest_count_that_clears: 58; rows_to_spare: 37
- `S2b cell0|pitch_9.362`: count: 96; of: 96; fraction: 1; floor: 0.6; smallest_count_that_clears: 58; rows_to_spare: 38
- `S2b cell2|pitch_8.64`: count: 96; of: 96; fraction: 1; floor: 0.6; smallest_count_that_clears: 58; rows_to_spare: 38
- `S2b cell2|pitch_9.362`: count: 95; of: 96; fraction: 0.9896; floor: 0.6; smallest_count_that_clears: 58; rows_to_spare: 37
- `S2b cell3|pitch_8.64`: count: 96; of: 96; fraction: 1; floor: 0.6; smallest_count_that_clears: 58; rows_to_spare: 38
- `S2b cell3|pitch_9.362`: count: 96; of: 96; fraction: 1; floor: 0.6; smallest_count_that_clears: 58; rows_to_spare: 38
- `S2c support | 8.64`: count: 36; of: 96; fraction: 0.375; floor: 0.2; smallest_count_that_clears: 20; rows_to_spare: 16
- `S2c support | 9.362`: count: 29; of: 96; fraction: 0.3021; floor: 0.2; smallest_count_that_clears: 20; rows_to_spare: 9
- `S2c support | pooled`: count: 65; of: 192; fraction: 0.3385; floor: 0.25; smallest_count_that_clears: 48; rows_to_spare: 17
- `S2c retention (not met; the absolute clause carries the rule)`: count: 65; of: 152; fraction: 0.4276; floor: 0.45; smallest_count_that_clears: 69; rows_to_spare: -4
- `shadow recovery`: count: 71; of: 106; fraction: 0.6698; floor: 0.5; smallest_count_that_clears: 53; rows_to_spare: 18

### 3.7 Cell 15

- `true_proposal_rows`: 192
- `other_rows`: 192
- `classes_of_the_other_rows`: WRONG: 192
- `pooled`: baseline_exp1010_verdict: 75 of 192 = 0.3906; exp1010_psdfb_verdict: 152 of 192 = 0.7917; x11_verdict: 75 of 192 = 0.3906; x11g_verdict: 75 of 192 = 0.3906; x13c_verdict: 65 of 192 = 0.3385; x13c_oneratio_verdict: 67 of 192 = 0.3490; x13c_supports_among_the_reference_supports: 65 of 152 = 0.4276
- `white`: baseline_exp1010_verdict: 42 of 96 = 0.4375; exp1010_psdfb_verdict: 88 of 96 = 0.9167; x11_verdict: 46 of 96 = 0.4792; x11g_verdict: 46 of 96 = 0.4792; x13c_verdict: 46 of 96 = 0.4792; x13c_oneratio_verdict: 46 of 96 = 0.4792; x13c_supports_among_the_reference_supports: 46 of 88 = 0.5227
- `correlated`: baseline_exp1010_verdict: 33 of 96 = 0.3438; exp1010_psdfb_verdict: 64 of 96 = 0.6667; x11_verdict: 29 of 96 = 0.3021; x11g_verdict: 29 of 96 = 0.3021; x13c_verdict: 19 of 96 = 0.1979; x13c_oneratio_verdict: 21 of 96 = 0.2188; x13c_supports_among_the_reference_supports: 19 of 64 = 0.2969
- `F3_voronoi_cellular`: baseline_exp1010_verdict: 24 of 64 = 0.3750; exp1010_psdfb_verdict: 51 of 64 = 0.7969; x11_verdict: 30 of 64 = 0.4688; x11g_verdict: 30 of 64 = 0.4688; x13c_verdict: 23 of 64 = 0.3594; x13c_oneratio_verdict: 23 of 64 = 0.3594; x13c_supports_among_the_reference_supports: 23 of 51 = 0.4510
- `F4_bandpass_warped`: baseline_exp1010_verdict: 27 of 64 = 0.4219; exp1010_psdfb_verdict: 57 of 64 = 0.8906; x11_verdict: 27 of 64 = 0.4219; x11g_verdict: 27 of 64 = 0.4219; x13c_verdict: 25 of 64 = 0.3906; x13c_oneratio_verdict: 27 of 64 = 0.4219; x13c_supports_among_the_reference_supports: 25 of 57 = 0.4386
- `F6_low_snr_faint`: baseline_exp1010_verdict: 24 of 64 = 0.3750; exp1010_psdfb_verdict: 44 of 64 = 0.6875; x11_verdict: 18 of 64 = 0.2812; x11g_verdict: 18 of 64 = 0.2812; x13c_verdict: 17 of 64 = 0.2656; x13c_oneratio_verdict: 17 of 64 = 0.2656; x13c_supports_among_the_reference_supports: 17 of 44 = 0.3864
- `veto_of_the_other_proposal_by_layer`: baseline_exp1010_verdict: 0 of 192 = 0.0000; exp1010_psdfb_verdict: 4 of 192 = 0.0208; x11_verdict: 4 of 192 = 0.0208; x11g_verdict: 4 of 192 = 0.0208; x13c_verdict: 3 of 192 = 0.0156; x13c_oneratio_verdict: 3 of 192 = 0.0156
- `false_decisions_of_x13c_in_cell_15`: 0

- `rows`: 192
- `all|8.64`:
  - `rows`: 96
  - `gate_displacement_vx_min_q1_median_q3_max`: [0.862, 1.295, 1.468, 1.684, 2.35]
  - `under_one_voxel`: 3 of 96 = 0.0312
  - `support_by_layer`: baseline_exp1010_verdict: 43 of 96 = 0.4479; exp1010_psdfb_verdict: 83 of 96 = 0.8646; x11_verdict: 40 of 96 = 0.4167; x11g_verdict: 40 of 96 = 0.4167; x13c_verdict: 36 of 96 = 0.3750; x13c_oneratio_verdict: 36 of 96 = 0.3750
  - `reasons_of_x13c_where_the_reference_supports`: ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 43; SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 36; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 4
- `all|9.362`:
  - `rows`: 96
  - `gate_displacement_vx_min_q1_median_q3_max`: [0.624, 1.205, 1.378, 1.471, 2.237]
  - `under_one_voxel`: 6 of 96 = 0.0625
  - `support_by_layer`: baseline_exp1010_verdict: 32 of 96 = 0.3333; exp1010_psdfb_verdict: 69 of 96 = 0.7188; x11_verdict: 35 of 96 = 0.3646; x11g_verdict: 35 of 96 = 0.3646; x13c_verdict: 29 of 96 = 0.3021; x13c_oneratio_verdict: 31 of 96 = 0.3229
  - `reasons_of_x13c_where_the_reference_supports`: ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 34; SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 29; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 4; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 2
- `white|8.64`:
  - `rows`: 48
  - `gate_displacement_vx_min_q1_median_q3_max`: [0.862, 1.255, 1.406, 1.559, 2.35]
  - `under_one_voxel`: 2 of 48 = 0.0417
  - `support_by_layer`: baseline_exp1010_verdict: 23 of 48 = 0.4792; exp1010_psdfb_verdict: 47 of 48 = 0.9792; x11_verdict: 23 of 48 = 0.4792; x11g_verdict: 23 of 48 = 0.4792; x13c_verdict: 23 of 48 = 0.4792; x13c_oneratio_verdict: 23 of 48 = 0.4792
  - `reasons_of_x13c_where_the_reference_supports`: ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 24; SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 23
- `white|9.362`:
  - `rows`: 48
  - `gate_displacement_vx_min_q1_median_q3_max`: [0.779, 1.199, 1.364, 1.464, 1.783]
  - `under_one_voxel`: 2 of 48 = 0.0417
  - `support_by_layer`: baseline_exp1010_verdict: 19 of 48 = 0.3958; exp1010_psdfb_verdict: 41 of 48 = 0.8542; x11_verdict: 23 of 48 = 0.4792; x11g_verdict: 23 of 48 = 0.4792; x13c_verdict: 23 of 48 = 0.4792; x13c_oneratio_verdict: 23 of 48 = 0.4792
  - `reasons_of_x13c_where_the_reference_supports`: SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 23; ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 18
- `correlated|8.64`:
  - `rows`: 48
  - `gate_displacement_vx_min_q1_median_q3_max`: [0.975, 1.369, 1.547, 1.773, 2.196]
  - `under_one_voxel`: 1 of 48 = 0.0208
  - `support_by_layer`: baseline_exp1010_verdict: 20 of 48 = 0.4167; exp1010_psdfb_verdict: 36 of 48 = 0.7500; x11_verdict: 17 of 48 = 0.3542; x11g_verdict: 17 of 48 = 0.3542; x13c_verdict: 13 of 48 = 0.2708; x13c_oneratio_verdict: 13 of 48 = 0.2708
  - `reasons_of_x13c_where_the_reference_supports`: ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 19; SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 13; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 4
- `correlated|9.362`:
  - `rows`: 48
  - `gate_displacement_vx_min_q1_median_q3_max`: [0.624, 1.222, 1.391, 1.488, 2.237]
  - `under_one_voxel`: 4 of 48 = 0.0833
  - `support_by_layer`: baseline_exp1010_verdict: 13 of 48 = 0.2708; exp1010_psdfb_verdict: 28 of 48 = 0.5833; x11_verdict: 12 of 48 = 0.2500; x11g_verdict: 12 of 48 = 0.2500; x13c_verdict: 6 of 48 = 0.1250; x13c_oneratio_verdict: 8 of 48 = 0.1667
  - `reasons_of_x13c_where_the_reference_supports`: ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 16; SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 6; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 4; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 2
- `by_family`:
  - `F3`:
    - `rows`: 64
    - `under_one_voxel`: 3 of 64 = 0.0469
    - `support_by_layer`: baseline_exp1010_verdict: 24 of 64 = 0.3750; exp1010_psdfb_verdict: 51 of 64 = 0.7969; x11_verdict: 30 of 64 = 0.4688; x11g_verdict: 30 of 64 = 0.4688; x13c_verdict: 23 of 64 = 0.3594; x13c_oneratio_verdict: 23 of 64 = 0.3594
  - `F4`:
    - `rows`: 64
    - `under_one_voxel`: 4 of 64 = 0.0625
    - `support_by_layer`: baseline_exp1010_verdict: 27 of 64 = 0.4219; exp1010_psdfb_verdict: 57 of 64 = 0.8906; x11_verdict: 27 of 64 = 0.4219; x11g_verdict: 27 of 64 = 0.4219; x13c_verdict: 25 of 64 = 0.3906; x13c_oneratio_verdict: 27 of 64 = 0.4219
  - `F6`:
    - `rows`: 64
    - `under_one_voxel`: 2 of 64 = 0.0312
    - `support_by_layer`: baseline_exp1010_verdict: 24 of 64 = 0.3750; exp1010_psdfb_verdict: 44 of 64 = 0.6875; x11_verdict: 18 of 64 = 0.2812; x11g_verdict: 18 of 64 = 0.2812; x13c_verdict: 17 of 64 = 0.2656; x13c_oneratio_verdict: 17 of 64 = 0.2656
- `wrong_proposal_34um`:
  - `rows`: 192
  - `veto_by_layer`: baseline_exp1010_verdict: 0 of 192 = 0.0000; exp1010_psdfb_verdict: 4 of 192 = 0.0208; x11_verdict: 4 of 192 = 0.0208; x11g_verdict: 4 of 192 = 0.0208; x13c_verdict: 3 of 192 = 0.0156; x13c_oneratio_verdict: 3 of 192 = 0.0156
  - `support_by_layer`: baseline_exp1010_verdict: 0 of 192 = 0.0000; exp1010_psdfb_verdict: 0 of 192 = 0.0000; x11_verdict: 0 of 192 = 0.0000; x11g_verdict: 0 of 192 = 0.0000; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000

### 3.8 The tilted cells

- `cell19`:
  - `positive_families|s0.5|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 137 of 192 = 0.7135; x11g_verdict: 136 of 192 = 0.7083; x13c_verdict: 116 of 192 = 0.6042; x13c_oneratio_verdict: 123 of 192 = 0.6406
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 136 of 192 = 0.7083; x11g_verdict: 135 of 192 = 0.7031; x13c_verdict: 115 of 192 = 0.5990; x13c_oneratio_verdict: 122 of 192 = 0.6354
    - `support_by_noise_model_x13c`: white: 83 of 96 = 0.8646; correlated_gaussian_sigma_0p6_vx: 33 of 96 = 0.3438
  - `positive_families|s0.5|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 142 of 192 = 0.7396; x11g_verdict: 140 of 192 = 0.7292; x13c_verdict: 128 of 192 = 0.6667; x13c_oneratio_verdict: 138 of 192 = 0.7188
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 109 of 192 = 0.5677; x11g_verdict: 109 of 192 = 0.5677; x13c_verdict: 98 of 192 = 0.5104; x13c_oneratio_verdict: 108 of 192 = 0.5625
    - `support_by_noise_model_x13c`: white: 89 of 96 = 0.9271; correlated_gaussian_sigma_0p6_vx: 39 of 96 = 0.4062
  - `positive_families|s1|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 109 of 192 = 0.5677; x11g_verdict: 108 of 192 = 0.5625; x13c_verdict: 6 of 192 = 0.0312; x13c_oneratio_verdict: 8 of 192 = 0.0417
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 113 of 192 = 0.5885; x11g_verdict: 113 of 192 = 0.5885; x13c_verdict: 6 of 192 = 0.0312; x13c_oneratio_verdict: 8 of 192 = 0.0417
    - `support_by_noise_model_x13c`: white: 1 of 96 = 0.0104; correlated_gaussian_sigma_0p6_vx: 5 of 96 = 0.0521
  - `positive_families|s1|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 111 of 192 = 0.5781; x11g_verdict: 109 of 192 = 0.5677; x13c_verdict: 96 of 192 = 0.5000; x13c_oneratio_verdict: 103 of 192 = 0.5365
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 94 of 192 = 0.4896; x11g_verdict: 94 of 192 = 0.4896; x13c_verdict: 81 of 192 = 0.4219; x13c_oneratio_verdict: 88 of 192 = 0.4583
    - `support_by_noise_model_x13c`: white: 69 of 96 = 0.7188; correlated_gaussian_sigma_0p6_vx: 27 of 96 = 0.2812
  - `all_four_families_as_the_scorer_pools|s0.5|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 139 of 256 = 0.5430; x11g_verdict: 138 of 256 = 0.5391; x13c_verdict: 118 of 256 = 0.4609; x13c_oneratio_verdict: 125 of 256 = 0.4883
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 136 of 256 = 0.5312; x11g_verdict: 135 of 256 = 0.5273; x13c_verdict: 115 of 256 = 0.4492; x13c_oneratio_verdict: 122 of 256 = 0.4766
    - `support_by_noise_model_x13c`: white: 85 of 128 = 0.6641; correlated_gaussian_sigma_0p6_vx: 33 of 128 = 0.2578
  - `all_four_families_as_the_scorer_pools|s0.5|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 142 of 256 = 0.5547; x11g_verdict: 140 of 256 = 0.5469; x13c_verdict: 128 of 256 = 0.5000; x13c_oneratio_verdict: 138 of 256 = 0.5391
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 109 of 256 = 0.4258; x11g_verdict: 109 of 256 = 0.4258; x13c_verdict: 98 of 256 = 0.3828; x13c_oneratio_verdict: 108 of 256 = 0.4219
    - `support_by_noise_model_x13c`: white: 89 of 128 = 0.6953; correlated_gaussian_sigma_0p6_vx: 39 of 128 = 0.3047
  - `all_four_families_as_the_scorer_pools|s1|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 109 of 256 = 0.4258; x11g_verdict: 108 of 256 = 0.4219; x13c_verdict: 6 of 256 = 0.0234; x13c_oneratio_verdict: 8 of 256 = 0.0312
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 114 of 256 = 0.4453; x11g_verdict: 114 of 256 = 0.4453; x13c_verdict: 7 of 256 = 0.0273; x13c_oneratio_verdict: 9 of 256 = 0.0352
    - `support_by_noise_model_x13c`: white: 1 of 128 = 0.0078; correlated_gaussian_sigma_0p6_vx: 5 of 128 = 0.0391
  - `all_four_families_as_the_scorer_pools|s1|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 111 of 256 = 0.4336; x11g_verdict: 109 of 256 = 0.4258; x13c_verdict: 96 of 256 = 0.3750; x13c_oneratio_verdict: 103 of 256 = 0.4023
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 94 of 256 = 0.3672; x11g_verdict: 94 of 256 = 0.3672; x13c_verdict: 81 of 256 = 0.3164; x13c_oneratio_verdict: 88 of 256 = 0.3438
    - `support_by_noise_model_x13c`: white: 69 of 128 = 0.5391; correlated_gaussian_sigma_0p6_vx: 27 of 128 = 0.2109
  - `classes`: CORRECT: 1024; WRONG: 1024
  - `false_decisions_by_layer`: baseline_exp1010_verdict: 0; exp1010_psdfb_verdict: 0; x11_verdict: 0; x11g_verdict: 0; x13c_verdict: 0; x13c_oneratio_verdict: 0
  - `reasons_of_x13c_on_true_proposals`:
    - `SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED`: 348
    - `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER`: 293
    - `ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF`: 123
    - `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG`: 114
    - `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE`: 49
    - `ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED`: 36
    - `ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE`: 33
    - `ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE`: 11
    - `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`: 8
    - `ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED`: 6
- `cell16`:
  - `positive_families|s2|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 6 of 192 = 0.0312; x11g_verdict: 6 of 192 = 0.0312; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 26 of 192 = 0.1354; x11g_verdict: 26 of 192 = 0.1354; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 96 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 96 = 0.0000
  - `positive_families|s2|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 10 of 192 = 0.0521; x11g_verdict: 10 of 192 = 0.0521; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 38 of 192 = 0.1979; x11g_verdict: 38 of 192 = 0.1979; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 96 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 96 = 0.0000
  - `positive_families|s3|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 0 of 192 = 0.0000; x11g_verdict: 0 of 192 = 0.0000; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 1 of 192 = 0.0052; x11g_verdict: 1 of 192 = 0.0052; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 96 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 96 = 0.0000
  - `positive_families|s3|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 0 of 192 = 0.0000; x11g_verdict: 0 of 192 = 0.0000; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 10 of 192 = 0.0521; x11g_verdict: 10 of 192 = 0.0521; x13c_verdict: 0 of 192 = 0.0000; x13c_oneratio_verdict: 0 of 192 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 96 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 96 = 0.0000
  - `all_four_families_as_the_scorer_pools|s2|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 6 of 256 = 0.0234; x11g_verdict: 6 of 256 = 0.0234; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 26 of 256 = 0.1016; x11g_verdict: 26 of 256 = 0.1016; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 128 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 128 = 0.0000
  - `all_four_families_as_the_scorer_pools|s2|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 10 of 256 = 0.0391; x11g_verdict: 10 of 256 = 0.0391; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 38 of 256 = 0.1484; x11g_verdict: 38 of 256 = 0.1484; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 128 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 128 = 0.0000
  - `all_four_families_as_the_scorer_pools|s3|along`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 0 of 256 = 0.0000; x11g_verdict: 0 of 256 = 0.0000; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 1 of 256 = 0.0039; x11g_verdict: 1 of 256 = 0.0039; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 128 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 128 = 0.0000
  - `all_four_families_as_the_scorer_pools|s3|across`:
    - `support_of_the_true_proposal`: exp1010_psdfb_verdict: 0 of 256 = 0.0000; x11g_verdict: 0 of 256 = 0.0000; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `veto_of_the_wrong_proposal`: exp1010_psdfb_verdict: 10 of 256 = 0.0391; x11g_verdict: 10 of 256 = 0.0391; x13c_verdict: 0 of 256 = 0.0000; x13c_oneratio_verdict: 0 of 256 = 0.0000
    - `support_by_noise_model_x13c`: white: 0 of 128 = 0.0000; correlated_gaussian_sigma_0p6_vx: 0 of 128 = 0.0000
  - `classes`: CORRECT: 1024; WRONG: 1024
  - `false_decisions_by_layer`: baseline_exp1010_verdict: 0; exp1010_psdfb_verdict: 0; x11_verdict: 0; x11g_verdict: 0; x13c_verdict: 0; x13c_oneratio_verdict: 0
  - `reasons_of_x13c_on_true_proposals`:
    - `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER`: 818
    - `ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`: 61
    - `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE`: 59
    - `ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF`: 40
    - `ABSTAIN_PROFILE_COMMON_SIGNAL_ODD_COLLAPSE`: 19
    - `ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG`: 16
    - `ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED`: 6
    - `ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE`: 4
    - `ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA`: 1

### 3.9 The lag ratios (post hoc)

- `rows_where_x11g_decides`: 1673
- `false_decisions_of_x11g`:
  - `rows`: 47
  - `drop1_lagc_ratio`: formed: 41; min_q1_median_q3_max: [0.7844, 0.8379, 0.8691, 0.9419, 1.102]; over_the_limit_of_0.25_as_the_rule_reads_it: 41 of 41 = 1.0000
  - `drop2_lagc_ratio`: formed: 41; min_q1_median_q3_max: [0.8002, 0.8621, 0.9414, 1.002, 1.152]; over_the_limit_of_0.25_as_the_rule_reads_it: 41 of 41 = 1.0000
  - `reasons_of_x13c`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 41; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 6
- `cells_0_2_3_where_x11g_decides`:
  - `rows`: 266
  - `drop1_lagc_ratio`: formed: 254; min_q1_median_q3_max: [-0.5202, -0.0573, -0.0067, 0.037, 6.955]; over_the_limit_of_0.25_as_the_rule_reads_it: 9 of 254 = 0.0354
  - `drop2_lagc_ratio`: formed: 247; min_q1_median_q3_max: [-1.004, -0.0538, -0.0054, 0.0404, 0.7227]; over_the_limit_of_0.25_as_the_rule_reads_it: 7 of 247 = 0.0283
  - `reasons_of_x13c`: SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 146; VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 86; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 22; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 12
- `cell_15_where_x11g_decides`:
  - `rows`: 102
  - `drop1_lagc_ratio`: formed: 92; min_q1_median_q3_max: [-0.2266, -0.0858, 0.0142, 0.1051, 0.3895]; over_the_limit_of_0.25_as_the_rule_reads_it: 5 of 92 = 0.0543
  - `drop2_lagc_ratio`: formed: 94; min_q1_median_q3_max: [-0.2895, -0.0633, 0.0361, 0.101, 2.574]; over_the_limit_of_0.25_as_the_rule_reads_it: 7 of 94 = 0.0745
  - `reasons_of_x13c`: SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 71; VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 11; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 10; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 10
- `cell_19_by_slope_and_direction`:
  - `s0.5|along`:
    - `rows`: 273
    - `drop1_lagc_ratio`: formed: 259; min_q1_median_q3_max: [-4.106, 0.1448, 0.1709, 0.2001, 0.3801]; over_the_limit_of_0.25_as_the_rule_reads_it: 20 of 259 = 0.0772
    - `drop2_lagc_ratio`: formed: 265; min_q1_median_q3_max: [-2.844, 0.1469, 0.1738, 0.2058, 0.3498]; over_the_limit_of_0.25_as_the_rule_reads_it: 14 of 265 = 0.0528
    - `reasons_of_x13c`: SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 118; VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 115; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 22; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 18
  - `s0.5|across`:
    - `rows`: 249
    - `drop1_lagc_ratio`: formed: 236; min_q1_median_q3_max: [-0.241, 0.0029, 0.0357, 0.0695, 0.2019]; over_the_limit_of_0.25_as_the_rule_reads_it: 0 of 236 = 0.0000
    - `drop2_lagc_ratio`: formed: 236; min_q1_median_q3_max: [-0.1783, 0.0161, 0.0386, 0.0654, 0.2359]; over_the_limit_of_0.25_as_the_rule_reads_it: 0 of 236 = 0.0000
    - `reasons_of_x13c`: SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 128; VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 98; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 23
  - `s1.0|along`:
    - `rows`: 222
    - `drop1_lagc_ratio`: formed: 211; min_q1_median_q3_max: [-3.061, 0.2862, 0.3051, 0.3303, 0.4431]; over_the_limit_of_0.25_as_the_rule_reads_it: 190 of 211 = 0.9005
    - `drop2_lagc_ratio`: formed: 208; min_q1_median_q3_max: [-2.223, 0.2877, 0.3071, 0.3355, 0.4779]; over_the_limit_of_0.25_as_the_rule_reads_it: 185 of 208 = 0.8894
    - `reasons_of_x13c`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 201; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 8; VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 7; SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 6
  - `s1.0|across`:
    - `rows`: 203
    - `drop1_lagc_ratio`: formed: 189; min_q1_median_q3_max: [-0.0499, 0.1116, 0.1471, 0.1796, 0.3078]; over_the_limit_of_0.25_as_the_rule_reads_it: 7 of 189 = 0.0370
    - `drop2_lagc_ratio`: formed: 199; min_q1_median_q3_max: [-0.1003, 0.1189, 0.1492, 0.1757, 0.3404]; over_the_limit_of_0.25_as_the_rule_reads_it: 8 of 199 = 0.0402
    - `reasons_of_x13c`: SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED: 96; VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED: 81; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 16; ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 10
- `cell_16_by_slope_and_direction`:
  - `s2.0|along`:
    - `rows`: 32
    - `drop1_lagc_ratio`: formed: 30; min_q1_median_q3_max: [0.3165, 0.4157, 0.4429, 0.4759, 0.5927]; over_the_limit_of_0.25_as_the_rule_reads_it: 30 of 30 = 1.0000
    - `drop2_lagc_ratio`: formed: 30; min_q1_median_q3_max: [0.3842, 0.4302, 0.4596, 0.4972, 0.5338]; over_the_limit_of_0.25_as_the_rule_reads_it: 30 of 30 = 1.0000
    - `reasons_of_x13c`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 31; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 1
  - `s2.0|across`:
    - `rows`: 48
    - `drop1_lagc_ratio`: formed: 46; min_q1_median_q3_max: [0.2824, 0.3777, 0.3919, 0.4487, 0.5591]; over_the_limit_of_0.25_as_the_rule_reads_it: 46 of 46 = 1.0000
    - `drop2_lagc_ratio`: formed: 47; min_q1_median_q3_max: [0.3362, 0.3913, 0.4263, 0.4588, 0.4995]; over_the_limit_of_0.25_as_the_rule_reads_it: 47 of 47 = 1.0000
    - `reasons_of_x13c`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 47; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 1
  - `s3.0|along`:
    - `rows`: 1
    - `drop1_lagc_ratio`: formed: 1; min_q1_median_q3_max: [0.5398, 0.5398, 0.5398, 0.5398, 0.5398]; over_the_limit_of_0.25_as_the_rule_reads_it: 1 of 1 = 1.0000
    - `drop2_lagc_ratio`: formed: 1; min_q1_median_q3_max: [0.5471, 0.5471, 0.5471, 0.5471, 0.5471]; over_the_limit_of_0.25_as_the_rule_reads_it: 1 of 1 = 1.0000
    - `reasons_of_x13c`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 1
  - `s3.0|across`:
    - `rows`: 10
    - `drop1_lagc_ratio`: formed: 9; min_q1_median_q3_max: [0.5368, 0.5744, 0.6148, 0.6426, 0.9281]; over_the_limit_of_0.25_as_the_rule_reads_it: 9 of 9 = 1.0000
    - `drop2_lagc_ratio`: formed: 9; min_q1_median_q3_max: [0.5726, 0.59, 0.6118, 0.6434, 0.6624]; over_the_limit_of_0.25_as_the_rule_reads_it: 9 of 9 = 1.0000
    - `reasons_of_x13c`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 10

On every false decision of `x11g`, in this stage and in three frozen batteries of Note 011:

- `what`: on a false decision the rule needs a formed ratio over its limit of 0.25; the smallest of these says how far the limit sits from the false decisions seen so far
- `Run F of Note 011 (confirmation battery)`:
  - `rows`: 18,432
  - `false_decisions_of_x11g`: 140
  - `ratios_formed_per_false_row`: 2: 137; 1: 3
  - `verdict_of_x13c_on_them`: ABSTAIN: 140
  - `largest_formed_ratio_min_q1_median_q3_max`: [0.6308, 0.9129, 0.9834, 1.084, 2.454]
  - `at_or_under`: 0.25: 0; 0.4: 0; 0.5: 0; 0.6: 0; 0.7: 1
- `Run P of Note 011 (pair-line probe)`:
  - `rows`: 4896
  - `false_decisions_of_x11g`: 44
  - `ratios_formed_per_false_row`: 2: 39; 1: 5
  - `verdict_of_x13c_on_them`: ABSTAIN: 44
  - `largest_formed_ratio_min_q1_median_q3_max`: [0.8028, 0.8725, 0.9896, 1.067, 1.389]
  - `at_or_under`: 0.25: 0; 0.4: 0; 0.5: 0; 0.6: 0; 0.7: 0
- `equal-grid regression of Note 011 (the worlds of Note 009)`:
  - `rows`: 10,368
  - `false_decisions_of_x11g`: 182
  - `ratios_formed_per_false_row`: 2: 142; 1: 40
  - `verdict_of_x13c_on_them`: ABSTAIN: 182
  - `largest_formed_ratio_min_q1_median_q3_max`: [0.4572, 0.8364, 0.9849, 1.153, 2.003]
  - `at_or_under`: 0.25: 0; 0.4: 0; 0.5: 4; 0.6: 11; 0.7: 26
- `Stage 3a`:
  - `rows`: 15,680
  - `false_decisions_of_x11g`: 47
  - `ratios_formed_per_false_row`: 2: 41; 0: 6
  - `verdict_of_x13c_on_them`: ABSTAIN: 47
  - `largest_formed_ratio_min_q1_median_q3_max`: [0.8269, 0.8754, 0.9414, 1.002, 1.152]
  - `at_or_under`: 0.25: 0; 0.4: 0; 0.5: 0; 0.6: 0; 0.7: 0
- `all_four`:
  - `false_decisions_with_a_formed_ratio`: 407
  - `smallest`: 0.4572
  - `at_or_under`: 0.25: 0; 0.4: 0; 0.5: 4; 0.6: 11; 0.7: 27

The false decisions no ratio reached, and what another limit would keep. A reading of rows already seen, not a proposal:

- `what`: post hoc. The limit of 0.25 is frozen; these rows have now been read, so any other value needs a fresh battery of its own. The smallest ratio on a false decision in earlier batteries is 0.41 (Probe T of Note 009) and 0.46 (the equal-grid regression).
- `my_reading_of_the_rule_reproduces_x13c_on_the_rows_where_x11g_decides`: rows: 1673; rows_that_differ_two_ratio_rule: 0; rows_that_differ_one_ratio_rule: 0
- `false_decisions_of_x11g_by_family`: F6_low_snr_faint: 12; F5_periodic_ribbed: 6; F4_bandpass_warped: 19; F3_voronoi_cellular: 10
- `false_decisions_of_x11g_with_no_ratio_formed`:
  - `rows`: 6
  - `units`: [[0, "F5_periodic_ribbed", 9.362, "B_to_A"]]
  - `subcases`: [s0.5_sh80_off_18, s1_sh80_off_18, s2_sh80_off_18, s2_sh80_off_extrap, s3_sh80_off_18, s3_sh80_off_extrap]
  - `why_unavailable`: the lag at the frozen stencil is on the edge of the search window: 6
  - `lag_norm_um_min_max`: [58.51, 60.2]
  - `verdict_of_the_one_ratio_shadow`: ABSTAIN: 6
  - `pair_line_defined_on`: 0
- `what_another_limit_would_keep_with_two_ratios_required`:
  - `0.25`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,154 of 1,622 = 0.7115
    - `outside_the_tilted_cells`: 505 of 584 = 0.8647
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [0, 48]; cell16|s2.0|along: [0, 32]; cell16|s3.0|across: [0, 10]; cell16|s3.0|along: [0, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [231, 271]; cell19|s1.0|across: [177, 203]; cell19|s1.0|along: [12, 221]
  - `0.30`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,233 of 1,622 = 0.7602
    - `outside_the_tilted_cells`: 516 of 584 = 0.8836
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [0, 48]; cell16|s2.0|along: [0, 32]; cell16|s3.0|across: [0, 10]; cell16|s3.0|along: [0, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [239, 271]; cell19|s1.0|across: [184, 203]; cell19|s1.0|along: [65, 221]
  - `0.35`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,344 of 1,622 = 0.8286
    - `outside_the_tilted_cells`: 525 of 584 = 0.8990
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [0, 48]; cell16|s2.0|along: [0, 32]; cell16|s3.0|across: [0, 10]; cell16|s3.0|along: [0, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [251, 271]; cell19|s1.0|across: [187, 203]; cell19|s1.0|along: [152, 221]
  - `0.40`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,403 of 1,622 = 0.8650
    - `outside_the_tilted_cells`: 529 of 584 = 0.9058
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [14, 48]; cell16|s2.0|along: [3, 32]; cell16|s3.0|across: [0, 10]; cell16|s3.0|along: [0, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [253, 271]; cell19|s1.0|across: [187, 203]; cell19|s1.0|along: [188, 221]
  - `0.45`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,437 of 1,622 = 0.8859
    - `outside_the_tilted_cells`: 530 of 584 = 0.9075
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [29, 48]; cell16|s2.0|along: [12, 32]; cell16|s3.0|across: [0, 10]; cell16|s3.0|along: [0, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [253, 271]; cell19|s1.0|across: [187, 203]; cell19|s1.0|along: [197, 221]
  - `0.50`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,465 of 1,622 = 0.9032
    - `outside_the_tilted_cells`: 531 of 584 = 0.9092
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [44, 48]; cell16|s2.0|along: [21, 32]; cell16|s3.0|across: [0, 10]; cell16|s3.0|along: [0, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [253, 271]; cell19|s1.0|across: [187, 203]; cell19|s1.0|along: [200, 221]
  - `0.60`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,483 of 1,622 = 0.9143
    - `outside_the_tilted_cells`: 535 of 584 = 0.9161
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [46, 48]; cell16|s2.0|along: [29, 32]; cell16|s3.0|across: [3, 10]; cell16|s3.0|along: [1, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [253, 271]; cell19|s1.0|across: [187, 203]; cell19|s1.0|along: [200, 221]
  - `0.75`:
    - `false_decisions_of_x11g_kept`: 0
    - `correct_decisions_of_x11g_kept`: 1,491 of 1,622 = 0.9192
    - `outside_the_tilted_cells`: 539 of 584 = 0.9229
    - `tilted_cells_positive_families_kept_of_correct_x11g`: cell16|s2.0|across: [46, 48]; cell16|s2.0|along: [29, 32]; cell16|s3.0|across: [7, 10]; cell16|s3.0|along: [1, 1]; cell19|s0.5|across: [226, 249]; cell19|s0.5|along: [253, 271]; cell19|s1.0|across: [187, 203]; cell19|s1.0|along: [200, 221]

### 3.10 The decoupled pair line (descriptive)

- `rows_with_a_line`: 14,258
- `undefined`: only 2 of 4 pairs gave an interior lag: 638; only 1 of 4 pairs gave an interior lag: 394; only 0 of 4 pairs gave an interior lag: 390
- `cell14_oblique_no_correspondence`: rows: 5589; intercept_norm_vx_min_q1_median_q3_max: [0.003, 0.181, 0.332, 0.659, 26.54]; slope_norm_um_per_vx_min_q1_median_q3_max: [0.043, 0.86, 1.899, 2.936, 41.31]; trend_share_min_q1_median_q3_max: [-145.2, 0.845, 0.992, 1.145, 893.7]
- `cells_0_2_realised_correct`: rows: 450; intercept_norm_vx_min_q1_median_q3_max: [0.079, 1.579, 2.394, 3.027, 34.09]; slope_norm_um_per_vx_min_q1_median_q3_max: [0.019, 0.168, 0.309, 0.737, 58.46]; trend_share_min_q1_median_q3_max: [-2.86, -0.06, 0.013, 0.131, 6.302]
- `cell19_true_proposal`: rows: 1006; intercept_norm_vx_min_q1_median_q3_max: [0.036, 1.903, 2.021, 2.162, 27.24]; slope_norm_um_per_vx_min_q1_median_q3_max: [0.123, 0.521, 0.934, 1.183, 34.81]; trend_share_min_q1_median_q3_max: [-39.8, 0.104, 0.212, 0.34, 25.39]
- `cell16_true_proposal`: rows: 1010; intercept_norm_vx_min_q1_median_q3_max: [0.399, 1.921, 2.044, 2.2, 32.35]; slope_norm_um_per_vx_min_q1_median_q3_max: [0.293, 2.058, 2.802, 3.058, 41.19]; trend_share_min_q1_median_q3_max: [-71.24, 0.503, 0.57, 0.669, 142]
- `cells_8_9_13_static_common`: rows: 1463; intercept_norm_vx_min_q1_median_q3_max: [0.006, 0.118, 0.225, 0.453, 22.55]; slope_norm_um_per_vx_min_q1_median_q3_max: [0.008, 0.153, 0.276, 0.548, 28.17]; trend_share_min_q1_median_q3_max: [-1,062.1, 0.266, 1.379, 2.433, 72.61]
- `false_decisions_of_x11g`: rows: 41; intercept_norm_vx_min_q1_median_q3_max: [0.008, 0.095, 0.19, 0.249, 0.568]; slope_norm_um_per_vx_min_q1_median_q3_max: [0.922, 1.043, 1.993, 2.113, 2.886]; trend_share_min_q1_median_q3_max: [0.823, 0.877, 0.965, 1.008, 1.105]

Where the lag test removed a decision of `x11g` (post hoc):

- `decisions_of_x11g_the_lag_test_removed`: 518
- `by_reason`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 406; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 112
- `false_ones`:
  - `rows`: 47
  - `rows_with_a_line`: 41
  - `why_no_line`: only 0 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 2
  - `intercept_norm_vx_min_q1_median_q3_max`: [0.0083, 0.0952, 0.1903, 0.2493, 0.5679]
  - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.9223, 1.043, 1.993, 2.113, 2.886]
  - `trend_share_min_q1_median_q3_max`: [0.8232, 0.877, 0.9648, 1.008, 1.105]
  - `largest_residual_um_min_q1_median_q3_max`: [0.0581, 0.1401, 0.2512, 0.3313, 0.7553]
  - `intercept_at_or_over_vx`: 0.5: 1 of 41 = 0.0244; 0.75: 0 of 41 = 0.0000; 1.0: 0 of 41 = 0.0000; 1.5: 0 of 41 = 0.0000
  - `rows_with_a_line_and_no_trend_share`: 0
  - `trend_share_at_or_under`: 0.25: 0 of 41 = 0.0000; 0.5: 0 of 41 = 0.0000; 0.75: 0 of 41 = 0.0000
- `correct_ones`:
  - `rows`: 468
  - `rows_with_a_line`: 460
  - `why_no_line`: only 2 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 3; only 0 of 4 pairs gave an interior lag: 1
  - `intercept_norm_vx_min_q1_median_q3_max`: [0.4561, 1.86, 1.982, 2.103, 14.8]
  - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.076, 0.809, 1.036, 1.321, 16.5]
  - `trend_share_min_q1_median_q3_max`: [-3.574, 0.2539, 0.3382, 0.4014, 1.48]
  - `largest_residual_um_min_q1_median_q3_max`: [0.038, 0.163, 0.2567, 0.4016, 18.62]
  - `intercept_at_or_over_vx`: 0.5: 459 of 460 = 0.9978; 0.75: 455 of 460 = 0.9891; 1.0: 452 of 460 = 0.9826; 1.5: 442 of 460 = 0.9609
  - `rows_with_a_line_and_no_trend_share`: 0
  - `trend_share_at_or_under`: 0.25: 113 of 460 = 0.2457; 0.5: 409 of 460 = 0.8891; 0.75: 458 of 460 = 0.9957
- `correct_ones_by_cell`:
  - `cell00`:
    - `rows`: 5
    - `rows_with_a_line`: 5
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.5056, 0.5436, 0.8154, 2.332, 2.408]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.1712, 0.1797, 0.2504, 0.2915, 2.098]
    - `trend_share_min_q1_median_q3_max`: [0.0229, 0.2433, 0.2627, 0.3313, 0.4443]
    - `largest_residual_um_min_q1_median_q3_max`: [0.2186, 0.2767, 0.2943, 0.3078, 3.417]
    - `intercept_at_or_over_vx`: 0.5: 5 of 5 = 1.0000; 0.75: 3 of 5 = 0.6000; 1.0: 2 of 5 = 0.4000; 1.5: 2 of 5 = 0.4000
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 2 of 5 = 0.4000; 0.5: 5 of 5 = 1.0000; 0.75: 5 of 5 = 1.0000
  - `cell02`:
    - `rows`: 12
    - `rows_with_a_line`: 12
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.4561, 0.7517, 1.152, 2.302, 2.677]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.098, 0.2578, 0.3402, 0.4574, 4.702]
    - `trend_share_min_q1_median_q3_max`: [-0.6258, -0.1327, 0.1018, 0.1859, 1.267]
    - `largest_residual_um_min_q1_median_q3_max`: [0.1712, 0.4133, 0.5583, 0.5826, 9.221]
    - `intercept_at_or_over_vx`: 0.5: 11 of 12 = 0.9167; 0.75: 9 of 12 = 0.7500; 1.0: 7 of 12 = 0.5833; 1.5: 4 of 12 = 0.3333
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 10 of 12 = 0.8333; 0.5: 10 of 12 = 0.8333; 0.75: 11 of 12 = 0.9167
  - `cell03`:
    - `rows`: 17
    - `rows_with_a_line`: 15
    - `why_no_line`: only 2 of 4 pairs gave an interior lag: 2
    - `intercept_norm_vx_min_q1_median_q3_max`: [3.229, 4.269, 4.768, 5.298, 6.494]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.076, 0.1562, 0.3865, 0.682, 0.9647]
    - `trend_share_min_q1_median_q3_max`: [-0.2016, -0.0824, -0.0228, -0.0099, 0.188]
    - `largest_residual_um_min_q1_median_q3_max`: [0.2283, 0.3175, 0.7396, 1.051, 2.393]
    - `intercept_at_or_over_vx`: 0.5: 15 of 15 = 1.0000; 0.75: 15 of 15 = 1.0000; 1.0: 15 of 15 = 1.0000; 1.5: 15 of 15 = 1.0000
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 15 of 15 = 1.0000; 0.5: 15 of 15 = 1.0000; 0.75: 15 of 15 = 1.0000
  - `cell04`:
    - `rows`: 9
    - `rows_with_a_line`: 9
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [1.172, 1.985, 2.172, 3.185, 3.99]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.2421, 0.3653, 0.5208, 0.6197, 0.7829]
    - `trend_share_min_q1_median_q3_max`: [-0.0933, -0.008, 0.047, 0.1815, 0.321]
    - `largest_residual_um_min_q1_median_q3_max`: [0.243, 0.2991, 0.4491, 0.5303, 1.373]
    - `intercept_at_or_over_vx`: 0.5: 9 of 9 = 1.0000; 0.75: 9 of 9 = 1.0000; 1.0: 9 of 9 = 1.0000; 1.5: 8 of 9 = 0.8889
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 8 of 9 = 0.8889; 0.5: 9 of 9 = 1.0000; 0.75: 9 of 9 = 1.0000
  - `cell05`:
    - `rows`: 11
    - `rows_with_a_line`: 9
    - `why_no_line`: only 0 of 4 pairs gave an interior lag: 1; only 1 of 4 pairs gave an interior lag: 1
    - `intercept_norm_vx_min_q1_median_q3_max`: [1.997, 3.561, 4.676, 5.114, 5.913]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.0979, 0.3794, 0.5748, 1.453, 1.886]
    - `trend_share_min_q1_median_q3_max`: [-0.0517, 0.0101, 0.0611, 0.2924, 0.4391]
    - `largest_residual_um_min_q1_median_q3_max`: [0.2826, 0.4823, 0.7078, 0.9594, 2.337]
    - `intercept_at_or_over_vx`: 0.5: 9 of 9 = 1.0000; 0.75: 9 of 9 = 1.0000; 1.0: 9 of 9 = 1.0000; 1.5: 9 of 9 = 1.0000
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 6 of 9 = 0.6667; 0.5: 9 of 9 = 1.0000; 0.75: 9 of 9 = 1.0000
  - `cell06`:
    - `rows`: 1
    - `rows_with_a_line`: 1
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [2.255, 2.255, 2.255, 2.255, 2.255]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [2.129, 2.129, 2.129, 2.129, 2.129]
    - `trend_share_min_q1_median_q3_max`: [0.4495, 0.4495, 0.4495, 0.4495, 0.4495]
    - `largest_residual_um_min_q1_median_q3_max`: [2.223, 2.223, 2.223, 2.223, 2.223]
    - `intercept_at_or_over_vx`: 0.5: 1 of 1 = 1.0000; 0.75: 1 of 1 = 1.0000; 1.0: 1 of 1 = 1.0000; 1.5: 1 of 1 = 1.0000
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 0 of 1 = 0.0000; 0.5: 1 of 1 = 1.0000; 0.75: 1 of 1 = 1.0000
  - `cell15`:
    - `rows`: 20
    - `rows_with_a_line`: 16
    - `why_no_line`: only 1 of 4 pairs gave an interior lag: 2; only 2 of 4 pairs gave an interior lag: 2
    - `intercept_norm_vx_min_q1_median_q3_max`: [1.144, 1.302, 1.569, 2.049, 14.8]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.1105, 0.367, 0.4276, 0.5944, 16.5]
    - `trend_share_min_q1_median_q3_max`: [-0.363, 0.097, 0.1883, 0.2147, 1.48]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0838, 0.2492, 0.3835, 0.6461, 18.62]
    - `intercept_at_or_over_vx`: 0.5: 16 of 16 = 1.0000; 0.75: 16 of 16 = 1.0000; 1.0: 16 of 16 = 1.0000; 1.5: 10 of 16 = 0.6250
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 13 of 16 = 0.8125; 0.5: 15 of 16 = 0.9375; 0.75: 15 of 16 = 0.9375
  - `cell16`:
    - `rows`: 91
    - `rows_with_a_line`: 91
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [1.703, 1.92, 1.996, 2.125, 2.308]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [1.476, 1.937, 2.021, 2.17, 3.191]
    - `trend_share_min_q1_median_q3_max`: [0.4216, 0.4788, 0.502, 0.5354, 0.7123]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0488, 0.2122, 0.2712, 0.374, 0.8781]
    - `intercept_at_or_over_vx`: 0.5: 91 of 91 = 1.0000; 0.75: 91 of 91 = 1.0000; 1.0: 91 of 91 = 1.0000; 1.5: 91 of 91 = 1.0000
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 0 of 91 = 0.0000; 0.5: 43 of 91 = 0.4725; 0.75: 91 of 91 = 1.0000
  - `cell17`:
    - `rows`: 4
    - `rows_with_a_line`: 4
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [3.785, 3.785, 4.676, 5.566, 5.566]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [2.85, 2.85, 3.882, 4.913, 4.913]
    - `trend_share_min_q1_median_q3_max`: [-3.574, -3.574, -2.657, -1.739, -1.739]
    - `largest_residual_um_min_q1_median_q3_max`: [4.656, 4.656, 7.26, 9.863, 9.863]
    - `intercept_at_or_over_vx`: 0.5: 4 of 4 = 1.0000; 0.75: 4 of 4 = 1.0000; 1.0: 4 of 4 = 1.0000; 1.5: 4 of 4 = 1.0000
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 4 of 4 = 1.0000; 0.5: 4 of 4 = 1.0000; 0.75: 4 of 4 = 1.0000
  - `cell19`:
    - `rows`: 298
    - `rows_with_a_line`: 298
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [1.61, 1.858, 1.975, 2.068, 2.309]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.2851, 0.8619, 1.013, 1.092, 1.472]
    - `trend_share_min_q1_median_q3_max`: [-0.0536, 0.2796, 0.3319, 0.356, 0.4695]
    - `largest_residual_um_min_q1_median_q3_max`: [0.038, 0.1429, 0.2184, 0.3345, 0.8905]
    - `intercept_at_or_over_vx`: 0.5: 298 of 298 = 1.0000; 0.75: 298 of 298 = 1.0000; 1.0: 298 of 298 = 1.0000; 1.5: 298 of 298 = 1.0000
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 55 of 298 = 0.1846; 0.5: 298 of 298 = 1.0000; 0.75: 298 of 298 = 1.0000
- `decisions_x13c_keeps`:
  - `rows`: 1155
  - `rows_with_a_line`: 1154
  - `why_no_line`: only 2 of 4 pairs gave an interior lag: 1
  - `intercept_norm_vx_min_q1_median_q3_max`: [0.4968, 1.933, 2.073, 2.65, 8.627]
  - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.0037, 0.2934, 0.467, 0.6337, 12.57]
  - `trend_share_min_q1_median_q3_max`: [-1.129, 0.0008, 0.0736, 0.1892, 2.599]
  - `largest_residual_um_min_q1_median_q3_max`: [0.042, 0.1756, 0.2993, 0.4846, 24.38]
  - `intercept_at_or_over_vx`: 0.5: 1,153 of 1,154 = 0.9991; 0.75: 1,149 of 1,154 = 0.9957; 1.0: 1,146 of 1,154 = 0.9931; 1.5: 1,121 of 1,154 = 0.9714
  - `rows_with_a_line_and_no_trend_share`: 0
  - `trend_share_at_or_under`: 0.25: 1,108 of 1,154 = 0.9601; 0.5: 1,152 of 1,154 = 0.9983; 0.75: 1,153 of 1,154 = 0.9991
- `all_false_decisions_of_the_reference_arm`:
  - `rows`: 186
  - `rows_with_a_line`: 180
  - `why_no_line`: only 0 of 4 pairs gave an interior lag: 4; only 1 of 4 pairs gave an interior lag: 2
  - `intercept_norm_vx_min_q1_median_q3_max`: [0.0083, 0.1233, 0.1905, 0.2959, 1.451]
  - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.1254, 0.7345, 1.059, 1.993, 2.949]
  - `trend_share_min_q1_median_q3_max`: [-8.18, 0.8279, 0.9469, 1.008, 4.686]
  - `largest_residual_um_min_q1_median_q3_max`: [0.0581, 0.1641, 0.3113, 0.4064, 0.9195]
  - `intercept_at_or_over_vx`: 0.5: 10 of 180 = 0.0556; 0.75: 4 of 180 = 0.0222; 1.0: 2 of 180 = 0.0111; 1.5: 0 of 180 = 0.0000
  - `rows_with_a_line_and_no_trend_share`: 1
  - `trend_share_at_or_under`: 0.25: 9 of 179 = 0.0503; 0.5: 12 of 179 = 0.0670; 0.75: 34 of 179 = 0.1899
- `cell_14_every_row`:
  - `rows`: 6144
  - `rows_with_a_line`: 5589
  - `why_no_line`: only 2 of 4 pairs gave an interior lag: 258; only 1 of 4 pairs gave an interior lag: 156; only 0 of 4 pairs gave an interior lag: 141
  - `intercept_norm_vx_min_q1_median_q3_max`: [0.0028, 0.1811, 0.3315, 0.6595, 26.54]
  - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.0434, 0.8603, 1.899, 2.936, 41.31]
  - `trend_share_min_q1_median_q3_max`: [-145.2, 0.8445, 0.9919, 1.145, 893.7]
  - `largest_residual_um_min_q1_median_q3_max`: [0.0461, 0.2911, 0.4735, 0.9975, 59.27]
  - `intercept_at_or_over_vx`: 0.5: 1,929 of 5,589 = 0.3451; 0.75: 1,311 of 5,589 = 0.2346; 1.0: 1,101 of 5,589 = 0.1970; 1.5: 984 of 5,589 = 0.1761
  - `rows_with_a_line_and_no_trend_share`: 0
  - `trend_share_at_or_under`: 0.25: 396 of 5,589 = 0.0709; 0.5: 591 of 5,589 = 0.1057; 0.75: 981 of 5,589 = 0.1755
- `cell_19_true_proposals_by_slope_and_direction`:
  - `s0.5|along`:
    - `rows`: 256
    - `rows_with_a_line`: 247
    - `why_no_line`: only 2 of 4 pairs gave an interior lag: 7; only 1 of 4 pairs gave an interior lag: 1; only 0 of 4 pairs gave an interior lag: 1
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.0947, 1.899, 2.017, 2.162, 15.91]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.1601, 0.4578, 0.5404, 0.7672, 21.29]
    - `trend_share_min_q1_median_q3_max`: [-2.374, 0.1684, 0.2013, 0.2545, 5.832]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0396, 0.1692, 0.2696, 0.5184, 50.49]
    - `intercept_at_or_over_vx`: 0.5: 245 of 247 = 0.9919; 0.75: 243 of 247 = 0.9838; 1.0: 243 of 247 = 0.9838; 1.5: 241 of 247 = 0.9757
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 184 of 247 = 0.7449; 0.5: 216 of 247 = 0.8745; 0.75: 219 of 247 = 0.8866
  - `s0.5|across`:
    - `rows`: 256
    - `rows_with_a_line`: 253
    - `why_no_line`: only 2 of 4 pairs gave an interior lag: 3
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.2019, 1.898, 2.03, 2.163, 23.31]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.1226, 0.4162, 0.5102, 0.7192, 31.89]
    - `trend_share_min_q1_median_q3_max`: [-13.63, 0.0238, 0.0688, 0.1306, 6.296]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0468, 0.1578, 0.2936, 0.7379, 47.78]
    - `intercept_at_or_over_vx`: 0.5: 252 of 253 = 0.9960; 0.75: 251 of 253 = 0.9921; 1.0: 250 of 253 = 0.9881; 1.5: 244 of 253 = 0.9644
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 214 of 253 = 0.8458; 0.5: 222 of 253 = 0.8775; 0.75: 226 of 253 = 0.8933
  - `s1.0|along`:
    - `rows`: 256
    - `rows_with_a_line`: 254
    - `why_no_line`: only 0 of 4 pairs gave an interior lag: 1; only 2 of 4 pairs gave an interior lag: 1
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.0362, 1.884, 1.999, 2.153, 27.24]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.2859, 0.9704, 1.074, 1.298, 34.81]
    - `trend_share_min_q1_median_q3_max`: [-39.79, 0.3095, 0.3438, 0.3916, 8.171]
    - `largest_residual_um_min_q1_median_q3_max`: [0.038, 0.1748, 0.2895, 0.61, 48.71]
    - `intercept_at_or_over_vx`: 0.5: 253 of 254 = 0.9961; 0.75: 251 of 254 = 0.9882; 1.0: 251 of 254 = 0.9882; 1.5: 248 of 254 = 0.9764
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 29 of 254 = 0.1142; 0.5: 225 of 254 = 0.8858; 0.75: 230 of 254 = 0.9055
  - `s1.0|across`:
    - `rows`: 256
    - `rows_with_a_line`: 252
    - `why_no_line`: only 2 of 4 pairs gave an interior lag: 4
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.295, 1.937, 2.033, 2.159, 16.62]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.1756, 0.9347, 1.044, 1.203, 21.39]
    - `trend_share_min_q1_median_q3_max`: [-3.673, 0.1648, 0.2092, 0.263, 25.39]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0515, 0.1738, 0.3018, 0.6725, 58.75]
    - `intercept_at_or_over_vx`: 0.5: 250 of 252 = 0.9921; 0.75: 250 of 252 = 0.9921; 1.0: 249 of 252 = 0.9881; 1.5: 246 of 252 = 0.9762
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 178 of 252 = 0.7063; 0.5: 213 of 252 = 0.8452; 0.75: 218 of 252 = 0.8651
- `cell_16_true_proposals_by_slope_and_direction`:
  - `s2.0|along`:
    - `rows`: 256
    - `rows_with_a_line`: 253
    - `why_no_line`: only 2 of 4 pairs gave an interior lag: 3
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.8923, 1.9, 2.027, 2.181, 15.62]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.5028, 1.95, 2.097, 2.261, 22.01]
    - `trend_share_min_q1_median_q3_max`: [-32.64, 0.4782, 0.5098, 0.5395, 10.38]
    - `largest_residual_um_min_q1_median_q3_max`: [0.086, 0.2148, 0.3677, 0.7612, 64.15]
    - `intercept_at_or_over_vx`: 0.5: 253 of 253 = 1.0000; 0.75: 253 of 253 = 1.0000; 1.0: 252 of 253 = 0.9960; 1.5: 250 of 253 = 0.9881
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 16 of 253 = 0.0632; 0.5: 98 of 253 = 0.3874; 0.75: 227 of 253 = 0.8972
  - `s2.0|across`:
    - `rows`: 256
    - `rows_with_a_line`: 256
    - `why_no_line`: none
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.9824, 1.915, 2.042, 2.177, 32.35]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.2927, 1.96, 2.061, 2.296, 41.19]
    - `trend_share_min_q1_median_q3_max`: [-71.24, 0.4727, 0.5148, 0.5642, 9.389]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0488, 0.2308, 0.3372, 0.6387, 56.69]
    - `intercept_at_or_over_vx`: 0.5: 256 of 256 = 1.0000; 0.75: 256 of 256 = 1.0000; 1.0: 255 of 256 = 0.9961; 1.5: 248 of 256 = 0.9688
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 13 of 256 = 0.0508; 0.5: 101 of 256 = 0.3945; 0.75: 217 of 256 = 0.8477
  - `s3.0|along`:
    - `rows`: 256
    - `rows_with_a_line`: 253
    - `why_no_line`: only 1 of 4 pairs gave an interior lag: 2; only 2 of 4 pairs gave an interior lag: 1
    - `intercept_norm_vx_min_q1_median_q3_max`: [1.496, 1.982, 2.089, 2.249, 22.92]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.8276, 2.876, 2.998, 3.166, 29.04]
    - `trend_share_min_q1_median_q3_max`: [-0.9883, 0.5701, 0.594, 0.6195, 142]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0733, 0.2413, 0.3967, 0.7771, 67.79]
    - `intercept_at_or_over_vx`: 0.5: 253 of 253 = 1.0000; 0.75: 253 of 253 = 1.0000; 1.0: 253 of 253 = 1.0000; 1.5: 252 of 253 = 0.9960
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 7 of 253 = 0.0277; 0.5: 13 of 253 = 0.0514; 0.75: 226 of 253 = 0.8933
  - `s3.0|across`:
    - `rows`: 256
    - `rows_with_a_line`: 248
    - `why_no_line`: only 2 of 4 pairs gave an interior lag: 7; only 1 of 4 pairs gave an interior lag: 1
    - `intercept_norm_vx_min_q1_median_q3_max`: [0.3987, 1.906, 2.028, 2.18, 19.17]
    - `slope_norm_um_per_vx_min_q1_median_q3_max`: [0.4129, 2.873, 2.951, 3.091, 22.2]
    - `trend_share_min_q1_median_q3_max`: [-2.688, 0.6531, 0.6762, 0.717, 7.749]
    - `largest_residual_um_min_q1_median_q3_max`: [0.0646, 0.242, 0.3569, 0.6515, 50.99]
    - `intercept_at_or_over_vx`: 0.5: 247 of 248 = 0.9960; 0.75: 247 of 248 = 0.9960; 1.0: 246 of 248 = 0.9919; 1.5: 240 of 248 = 0.9677
    - `rows_with_a_line_and_no_trend_share`: 0
    - `trend_share_at_or_under`: 0.25: 13 of 248 = 0.0524; 0.5: 19 of 248 = 0.0766; 0.75: 212 of 248 = 0.8548

### 3.11 The one-ratio shadow, the baseline column, the routing

- `shadow_one_ratio`:
  - `signed_decisions`: 1226
  - `false_decisions`: 0
  - `parents_with_a_false_decision`: []
  - `rows_where_it_differs_from_the_primary`: 71
  - `of_them_the_shadow_decides`: 71
  - `of_them_the_primary_decides`: 0
  - `lost_as_the_scorer_counts`: 71 of 106 = 0.6698
  - `lost_with_a_correspondence_only`: 71 of 106 = 0.6698
  - `lost_rows_by_cell`: cell03: 17; cell19: 65; cell15: 10; cell16: 2; cell05: 4; cell04: 3; cell02: 4; cell00: 1
  - `lost_rows_by_truth_class`: WRONG: 58; CORRECT: 48
- `baseline_on_frozen_noise_against_reference_under_NX`:
  - `rows_where_the_two_verdicts_differ`: 1315
  - `pairs`: ABSTAIN->SUPPORT: 546; ABSTAIN->CONTRADICT: 424; SUPPORT->ABSTAIN: 182; CONTRADICT->ABSTAIN: 163
- `psd_routing`:
  - `psd_backstop_exception_routed_n`:
    - `rows_with_any`: 0
    - `total`: 0
    - `by_cell`: none
  - `psd_committed_raised_n`:
    - `rows_with_any`: 0
    - `total`: 0
    - `by_cell`: none
  - `psd_fallback_used_n`:
    - `rows_with_any`: 9
    - `total`: 15
    - `by_cell`: cell03: 1; cell14: 6; cell01: 1; cell17: 1
  - `psd_input_singular_routed_n`:
    - `rows_with_any`: 9
    - `total`: 15
    - `by_cell`: cell03: 1; cell14: 6; cell01: 1; cell17: 1
- `exceptions_caught_inside_the_arm`:
  - `rows_with_a_fold_fit_exception`: 0
  - `fold_fit_exceptions_total`: 0
  - `first_exception_by_kind`: none
  - `by_family_and_cell`: none
  - `verdict_of_the_reference_on_those_rows`: none
  - `verdict_of_x11g_on_those_rows`: none
  - `reasons_of_x11g_on_those_rows`: none
  - `rows_with_an_evaluator_message`: 0
  - `evaluator_message_by_kind`: none
  - `rows_where_the_evaluation_raised`: 0

### 3.12 The decisions of `x13c`, decisions near the tolerance, and what each layer gives up (post hoc)

- `signed`: 1155
- `supports_of_a_CORRECT_proposal`: 634
- `vetoes_of_a_WRONG_proposal`: 520
- `vetoes_without_correspondence`: 1
- `false`: 0
- `by_cell_and_kind`:
  - `cell00`: SUPPORT of CORRECT: 90
  - `cell02`: SUPPORT of CORRECT: 56
  - `cell03`: CONTRADICT of WRONG: 86
  - `cell04`: SUPPORT of CORRECT: 68
  - `cell05`: CONTRADICT of WRONG: 114
  - `cell06`: CONTRADICT of WRONG: 1; SUPPORT of CORRECT: 1
  - `cell07`: CONTRADICT of WRONG: 7
  - `cell10`: CONTRADICT of NO_CORRESPONDENCE: 1
  - `cell15`: SUPPORT of CORRECT: 71; CONTRADICT of WRONG: 11
  - `cell19`: SUPPORT of CORRECT: 348; CONTRADICT of WRONG: 301
- `by_family`: F3_voronoi_cellular: 357; F4_bandpass_warped: 416; F6_low_snr_faint: 365; F5_periodic_ribbed: 17
- `by_noise_model`: white: 800; correlated_gaussian_sigma_0p6_vx: 355
- `by_pitch`: 8.64: 649; 9.362: 506
- `rows_on_which_a_rule_could_be_false`: SUPPORT_would_be_false: 12,338; veto_would_be_false: 3342

- `rows_with_a_labelled_error`: 7040
- `rows_labelled_within_um_of_the_tolerance`: 1.0: 145; 2.0: 252; 3.0: 508; 5.0: 788
- `by_cell_within_5um`: cell00: 21; cell02: 31; cell03: 33; cell04: 21; cell05: 9; cell06: 218; cell07: 199; cell12: 256
- `by_layer`:
  - `baseline_exp1010_verdict`:
    - `signed_within_um_of_the_tolerance`: 1.0: 0; 2.0: 0; 3.0: 0; 5.0: 0
    - `largest_labelled_error_of_a_SUPPORT_um`: 19.3
    - `smallest_labelled_error_of_a_veto_um`: 31.25
    - `labelled_error_of_the_SUPPORTs_min_q1_median_q3_max`: [0, 1.25, 2.5, 2.5, 19.3]
    - `labelled_error_of_the_vetoes_min_q1_median_q3_max`: [31.25, 34.09, 35.25, 36.5, 45.2]
    - `supports`: 591
    - `vetoes`: 536
  - `exp1010_psdfb_verdict`:
    - `signed_within_um_of_the_tolerance`: 1.0: 0; 2.0: 0; 3.0: 0; 5.0: 0
    - `largest_labelled_error_of_a_SUPPORT_um`: 18.87
    - `smallest_labelled_error_of_a_veto_um`: 30.68
    - `labelled_error_of_the_SUPPORTs_min_q1_median_q3_max`: [0, 1.25, 2.5, 11.33, 18.87]
    - `labelled_error_of_the_vetoes_min_q1_median_q3_max`: [30.68, 34.09, 35.25, 36.5, 60]
    - `supports`: 932
    - `vetoes`: 784
  - `x11_verdict`:
    - `signed_within_um_of_the_tolerance`: 1.0: 0; 2.0: 0; 3.0: 0; 5.0: 0
    - `largest_labelled_error_of_a_SUPPORT_um`: 18.87
    - `smallest_labelled_error_of_a_veto_um`: 30.68
    - `labelled_error_of_the_SUPPORTs_min_q1_median_q3_max`: [0, 1.25, 2.5, 13.47, 18.87]
    - `labelled_error_of_the_vetoes_min_q1_median_q3_max`: [30.68, 34.09, 35.25, 36.5, 60]
    - `supports`: 849
    - `vetoes`: 781
  - `x11g_verdict`:
    - `signed_within_um_of_the_tolerance`: 1.0: 0; 2.0: 0; 3.0: 0; 5.0: 0
    - `largest_labelled_error_of_a_SUPPORT_um`: 18.87
    - `smallest_labelled_error_of_a_veto_um`: 30.68
    - `labelled_error_of_the_SUPPORTs_min_q1_median_q3_max`: [0, 1.25, 2.5, 13.32, 18.87]
    - `labelled_error_of_the_vetoes_min_q1_median_q3_max`: [30.68, 34.09, 35.25, 36.5, 60]
    - `supports`: 841
    - `vetoes`: 781
  - `x13c_verdict`:
    - `signed_within_um_of_the_tolerance`: 1.0: 0; 2.0: 0; 3.0: 0; 5.0: 0
    - `largest_labelled_error_of_a_SUPPORT_um`: 18.87
    - `smallest_labelled_error_of_a_veto_um`: 30.68
    - `labelled_error_of_the_SUPPORTs_min_q1_median_q3_max`: [0, 1.25, 1.875, 14.61, 18.87]
    - `labelled_error_of_the_vetoes_min_q1_median_q3_max`: [30.68, 34.02, 34.48, 35.25, 46.74]
    - `supports`: 634
    - `vetoes`: 520
  - `x13c_oneratio_verdict`:
    - `signed_within_um_of_the_tolerance`: 1.0: 0; 2.0: 0; 3.0: 0; 5.0: 0
    - `largest_labelled_error_of_a_SUPPORT_um`: 18.87
    - `smallest_labelled_error_of_a_veto_um`: 30.68
    - `labelled_error_of_the_SUPPORTs_min_q1_median_q3_max`: [0, 1.25, 1.25, 14.54, 18.87]
    - `labelled_error_of_the_vetoes_min_q1_median_q3_max`: [30.68, 34.02, 34.48, 35.25, 46.74]
    - `supports`: 668
    - `vetoes`: 557
- `the_twelve_decisions_of_x13c_nearest_the_tolerance`: 12 records
  - parent_idx: 58; family: F3_voronoi_cellular; cell: 7; pitch_um: 8.64; direction: A_to_B; subcase_label: ring_fitted; noise_model: correlated_gaussian_sigma_0p6_vx; true_median_error_um: 30.68; realized_truth_class: WRONG; x13c_verdict: CONTRADICT; error_estimate_um: 31.37; error_ci_low_um: 25.41; error_ci_high_um: 38.67; entropy_tuple: [1,069,700, 10,697,005, 58, 70]
  - parent_idx: 41; family: F4_bandpass_warped; cell: 7; pitch_um: 8.64; direction: A_to_B; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 30.98; realized_truth_class: WRONG; x13c_verdict: CONTRADICT; error_estimate_um: 30.84; error_ci_low_um: 25.2; error_ci_high_um: 37.42; entropy_tuple: [1,069,700, 10,697,005, 41, 1070]
  - parent_idx: 41; family: F6_low_snr_faint; cell: 0; pitch_um: 8.64; direction: A_to_B; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.87; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 18.54; error_ci_low_um: 13.19; error_ci_high_um: 24.85; entropy_tuple: [1,069,700, 10,697,005, 41, 2000]
  - parent_idx: 5; family: F6_low_snr_faint; cell: 3; pitch_um: 8.64; direction: B_to_A; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 31.17; realized_truth_class: WRONG; x13c_verdict: CONTRADICT; error_estimate_um: 30.99; error_ci_low_um: 25.32; error_ci_high_um: 38.16; entropy_tuple: [1,069,700, 10,697,005, 5, 2030]
  - parent_idx: 41; family: F6_low_snr_faint; cell: 0; pitch_um: 8.64; direction: B_to_A; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.77; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 18.38; error_ci_low_um: 12.91; error_ci_high_um: 24.47; entropy_tuple: [1,069,700, 10,697,005, 41, 2000]
  - parent_idx: 0; family: F3_voronoi_cellular; cell: 5; pitch_um: 8.64; direction: A_to_B; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 31.25; realized_truth_class: WRONG; x13c_verdict: CONTRADICT; error_estimate_um: 33.41; error_ci_low_um: 26.65; error_ci_high_um: 40.35; entropy_tuple: [1,069,700, 10,697,005, 0, 50]
  - parent_idx: 41; family: F6_low_snr_faint; cell: 0; pitch_um: 9.362; direction: A_to_B; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.68; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 17.74; error_ci_low_um: 11.67; error_ci_high_um: 24.81; entropy_tuple: [1,069,700, 10,697,005, 41, 2001]
  - parent_idx: 41; family: F6_low_snr_faint; cell: 4; pitch_um: 8.64; direction: A_to_B; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.58; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 16.73; error_ci_low_um: 10.8; error_ci_high_um: 24.07; entropy_tuple: [1,069,700, 10,697,005, 41, 2040]
  - parent_idx: 5; family: F3_voronoi_cellular; cell: 0; pitch_um: 8.64; direction: B_to_A; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.56; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 18.67; error_ci_low_um: 13.47; error_ci_high_um: 24.65; entropy_tuple: [1,069,700, 10,697,005, 5, 0]
  - parent_idx: 41; family: F6_low_snr_faint; cell: 4; pitch_um: 9.362; direction: A_to_B; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.4; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 17.27; error_ci_low_um: 11.89; error_ci_high_um: 24.37; entropy_tuple: [1,069,700, 10,697,005, 41, 2041]
  - parent_idx: 48; family: F6_low_snr_faint; cell: 0; pitch_um: 9.362; direction: B_to_A; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.39; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 18.49; error_ci_low_um: 12.11; error_ci_high_um: 24.9; entropy_tuple: [1,069,700, 10,697,005, 48, 2001]
  - parent_idx: 5; family: F4_bandpass_warped; cell: 0; pitch_um: 9.362; direction: A_to_B; subcase_label: ring_fitted; noise_model: white; true_median_error_um: 18.23; realized_truth_class: CORRECT; x13c_verdict: SUPPORT; error_estimate_um: 18.78; error_ci_low_um: 13.37; error_ci_high_um: 24.93; entropy_tuple: [1,069,700, 10,697,005, 5, 1001]

- `white`:
  - `rows`: 7840
  - `correct_decisions_by_layer`: baseline_exp1010_verdict: 696; exp1010_psdfb_verdict: 1132; x11_verdict: 1090; x11g_verdict: 1082; x13c_verdict: 799; x13c_oneratio_verdict: 828
  - `steps`:
    - `exp1010_psdfb_verdict->x11_verdict`:
      - `correct_decisions_before`: 1132
      - `given_up`: 42
      - `share`: 0.0371
      - `reasons`: ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 42
      - `by_cell`: cell15: 42
    - `x11_verdict->x11g_verdict`:
      - `correct_decisions_before`: 1090
      - `given_up`: 8
      - `share`: 0.0073
      - `reasons`: ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD: 8
      - `by_cell`: cell00: 4; cell15: 2; cell02: 1; cell04: 1
    - `x11g_verdict->x13c_verdict`:
      - `correct_decisions_before`: 1082
      - `given_up`: 283
      - `share`: 0.2616
      - `reasons`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 244; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 39
      - `by_cell`: cell19: 190; cell16: 66; cell02: 10; cell03: 7; cell05: 5; cell04: 2; cell00: 2; cell15: 1
- `corre`:
  - `rows`: 7840
  - `correct_decisions_by_layer`: baseline_exp1010_verdict: 431; exp1010_psdfb_verdict: 584; x11_verdict: 540; x11g_verdict: 540; x13c_verdict: 355; x13c_oneratio_verdict: 397
  - `steps`:
    - `exp1010_psdfb_verdict->x11_verdict`:
      - `correct_decisions_before`: 584
      - `given_up`: 44
      - `share`: 0.0753
      - `reasons`: ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED: 42; ABSTAIN_FIT_ENDED_ON_LINEAR_BOUND: 2
      - `by_cell`: cell15: 35; cell19: 7; cell03: 2
    - `x11_verdict->x11g_verdict`:
      - `correct_decisions_before`: 540
      - `given_up`: 0
      - `share`: 0
      - `reasons`: none
      - `by_cell`: none
    - `x11g_verdict->x13c_verdict`:
      - `correct_decisions_before`: 540
      - `given_up`: 185
      - `share`: 0.3426
      - `reasons`: ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG: 118; ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE: 67
      - `by_cell`: cell19: 108; cell16: 25; cell15: 19; cell03: 10; cell04: 7; cell05: 6; cell17: 4; cell00: 3

### 3.13 Cost

- `core_seconds_total`: 51,294.6
- `core_hours_total`: 14.25
- `wall_seconds_all_invocations`: 7,429.9
- `wall_hours_all_invocations`: 2.06
- `workers_last_invocation`: 7
- `invocations`: 1
- `units_reused_after_an_interruption`: 0
- `core_minutes_per_parent_min_median_max`: [36.7, 57.9, 64.2]
- `seconds_per_observation_evaluation_mean_median_max`: [3.078, 2.987, 12.01]
- `seconds_build_total`: 3,004.4
- `seconds_evaluation_total`: 48,270.8
- `seconds_per_observation_by_family_mean`: F3_voronoi_cellular: 3.039; F4_bandpass_warped: 3.188; F6_low_snr_faint: 2.923; F5_periodic_ribbed: 3.163
- `seconds_per_observation_by_pitch_mean`: 8.64: 3.308; 9.362: 2.849
- `seconds_per_observation_by_cell_mean`: cell00: 4.326; cell01: 3.526; cell02: 3.578; cell03: 3.829; cell04: 4.291; cell05: 4.446; cell06: 3.686; cell07: 3.618; cell08: 3.48; cell09: 3.664; cell10: 3.16; cell11: 3.625; cell12: 3.876; cell13: 3.82; cell14: 2.697; cell15: 4.077; cell16: 1.765; cell17: 3.961; cell18: 0.696; cell19: 3.878
- `stage_3b_estimate_48_parents`: core_hours: 42.7; wall_hours_at_the_same_workers_and_load: 6.2; wall_hours_from_core_seconds_over_workers: 6.1; assumption: the same machine with nothing else heavy beside it, the same number of workers, and the other 48 parents costing what these 16 cost (they are the other three cosets of one balanced relation)

- `core_minutes_per_parent_mean_by_lattice_position_and_noise_model`: chart_samples_half_way_between_voxels | correlated_gaussian_sigma_0p6_vx: [37.8, 4]; chart_samples_half_way_between_voxels | white: [53.8, 4]; chart_samples_on_voxel_centres | correlated_gaussian_sigma_0p6_vx: [61.7, 4]; chart_samples_on_voxel_centres | white: [60.5, 4]
- `core_hours_total`: 14.25
- `seconds_per_observation_mean_by_cell`: cell00: 4.33; cell01: 3.53; cell02: 3.58; cell03: 3.83; cell04: 4.29; cell05: 4.45; cell06: 3.69; cell07: 3.62; cell08: 3.48; cell09: 3.66; cell10: 3.16; cell11: 3.62; cell12: 3.88; cell13: 3.82; cell14: 2.7; cell15: 4.08; cell16: 1.77; cell17: 3.96; cell18: 0.7; cell19: 3.88
- `share_of_the_core_time_by_cell`: cell00: 0.0229; cell01: 0.0187; cell02: 0.019; cell03: 0.0203; cell04: 0.0228; cell05: 0.0236; cell06: 0.0195; cell07: 0.0192; cell08: 0.0185; cell09: 0.0583; cell10: 0.0168; cell11: 0.0192; cell12: 0.0206; cell13: 0.0405; cell14: 0.3432; cell15: 0.0432; cell16: 0.0749; cell17: 0.0315; cell18: 0.0028; cell19: 0.1646
- `note`: the other 48 parents hold each combination of lattice position and noise model 12 times, as these 16 hold each 4 times, so three times the measured total is the estimate

### 3.14 A forecast for 64 parents (not a result)

- `what`: a forecast, not a result: the 16 parents of Stage 3a as they are, and 48 more resampled from them. It says nothing about S1 (no false decision has been seen, so there is nothing to resample) and it assumes the other three cosets are like this one.
- `resamples`: 20,000
- `seed`: 20,261,225
- `the 48 new parents drawn from the 16 seen, 24 of each noise model`:
  - `S2_primary_met`: 1
  - `S2_correlated_subfloor_met`: 0.838
  - `S2_met`: 0.838
  - `S2c_absolute_clause_met`: 0.9998
  - `S2c_retention_clause_met`: 0.2322
  - `S2c_met`: 0.9998
  - `S2_and_S2c_met`: 0.8378
  - `figures_95_interval`: support|8.64: [0.4155, 0.445, 0.4758]; veto|8.64: [0.4193, 0.4583, 0.4974]; corr_support|8.64: [0.2552, 0.3021, 0.3516]; corr_veto|8.64: [0.2604, 0.3125, 0.3698]; cell15|8.64: [0.3307, 0.375, 0.4193]; support|9.362: [0.291, 0.3194, 0.3482]; veto|9.362: [0.388, 0.4375, 0.4818]; corr_support|9.362: [0.1316, 0.1684, 0.2073]; corr_veto|9.362: [0.2604, 0.3125, 0.3646]; cell15|9.362: [0.2422, 0.3021, 0.362]
  - `correlated_subfloor_by_figure`: corr_support|8.64: 1; corr_veto|8.64: 1; corr_support|9.362: 0.838; corr_veto|9.362: 1
- `the same, with the weight of each seen parent itself uncertain (Dirichlet weights)`:
  - `S2_primary_met`: 0.9951
  - `S2_correlated_subfloor_met`: 0.6774
  - `S2_met`: 0.6772
  - `S2c_absolute_clause_met`: 0.9595
  - `S2c_retention_clause_met`: 0.3415
  - `S2c_met`: 0.9595
  - `S2_and_S2c_met`: 0.6466
  - `figures_95_interval`: support|8.64: [0.3898, 0.4446, 0.5033]; veto|8.64: [0.388, 0.4583, 0.5312]; corr_support|8.64: [0.2161, 0.2995, 0.3932]; corr_veto|8.64: [0.2292, 0.3073, 0.4271]; cell15|8.64: [0.2891, 0.375, 0.4635]; support|9.362: [0.266, 0.319, 0.3734]; veto|9.362: [0.3385, 0.4401, 0.5182]; corr_support|9.362: [0.105, 0.1658, 0.2474]; corr_veto|9.362: [0.2083, 0.3125, 0.4062]; cell15|9.362: [0.1901, 0.3021, 0.4167]
  - `correlated_subfloor_by_figure`: corr_support|8.64: 1; corr_veto|8.64: 1; corr_support|9.362: 0.6786; corr_veto|9.362: 0.9988

## 4. After the stage: replays of seen worlds

### 4.1 Cell 9 with the touching pixels taken out, and two whole units again

- `ledger`: started_utc: 2026-12-25T07:40:22Z; ended_utc: 2026-12-25T07:58:59Z; elapsed_s_this_invocation: 1,116.4; units_total: 130; units_run_in_this_invocation: 130; units_reused_from_an_interrupted_invocation: 0; workers: 7
- `reproducibility_whole_units`:
  - `units`: 2 records
    - parent_idx: 0; family: F3_voronoi_cellular; pitch_um: 9.362; rows: 118; build_failures: 0; cells_that_differ: 0; resolved_backend: [rust]; seconds_unit: 325.6
    - parent_idx: 63; family: F6_low_snr_faint; pitch_um: 8.64; rows: 124; build_failures: 0; cells_that_differ: 0; resolved_backend: [rust]; seconds_unit: 273.3
  - `rows`: 242
  - `cells_compared`: 43,076
  - `cells_that_differ`: 0
  - `columns_that_differ`: none
- `reproducibility_cell_9_as_built`:
  - `rows`: 768
  - `identity_cells_compared`: 8448
  - `identity_cells_that_differ`: 0
  - `arm_cells_compared`: 104,448
  - `arm_cells_that_differ`: 0
  - `columns_that_differ`: none
  - `raised`: 0
- `cell_9_trimmed_against_as_built`:
  - `rows`: 768
  - `rows_with_an_overlap`: 768
  - `rows_with_an_overlap_left_after_trimming`: 0
  - `rows_with_a_touching_px_in_the_source_mask`: 0
  - `rows_with_a_touching_px_in_the_destination_mask`: 768
  - `rows_with_a_touching_px_in_the_target`: 0
  - `raised_with_trimmed_masks`: 0
  - `rows_with_any_differing_cell`: 745
  - `rows_with_a_differing_verdict_or_reason`: 5
  - `cells_compared`: 104,448
  - `cells_that_differ`: 3966
  - `columns_that_differ`:
    - `anchor_z_obs_odd`: 644
    - `bg_var_committed_over_calibrated`: 570
    - `rho_hat`: 560
    - `cvq_unexpl_frac`: 279
    - `anchor_unexpl_frac`: 232
    - `p_out_op_null`: 113
    - `corr_at_proposal`: 90
    - `lin_frob`: 87
    - `d_inv_med_norm_um`: 83
    - `d_fwd_med_norm_um`: 83
    - `d_rel_med_norm_um`: 83
    - `d_fwd_fit_landmarks_um`: 83
    - `n_eff`: 83
    - `corr_peak`: 83
    - `baseline_exp1010_nonrigid_ci_high_um`: 82
    - `d_inv_med_u_um`: 81
    - `d_inv_med_v_um`: 80
    - `baseline_exp1010_error_estimate_um`: 80
    - `error_estimate_um`: 79
    - `nonrigid_orig_ci_high_um`: 77
    - `baseline_exp1010_nonrigid_ci_low_um`: 74
    - `nonrigid_orig_ci_low_um`: 54
    - `error_ci_high_um`: 51
    - `cvq_median_total_shift_um`: 39
    - `d_gate_um`: 38
    - `error_ci_low_um`: 25
    - `d_gate_vx`: 19
    - `cvq_odd_corr`: 18
    - `n_ray_continuity_kept`: 18
    - `n_final_fitted`: 15
    - `lost_from_original_frac`: 15
    - `w_hi`: 12
    - `anchor_odd_corr`: 10
    - `anchor_direct_corr`: 4
    - `baseline_exp1010_reason`: 3
    - `exp1010_psdfb_reason`: 2
    - `x11_reason`: 2
    - `x11g_reason`: 2
    - `x13c_reason`: 2
    - `x13c_oneratio_reason`: 2
  - `verdict_changes`: none
  - `voxels_in_both_min_q1_median_q3_max`: [4, 154, 308, 484, 1,008.0]
  - `share_of_the_voxels_under_the_masks_min_q1_median_q3_max`: [0.0002, 0.0058, 0.0117, 0.0183, 0.0396]
  - `destination_px_touching_min_q1_median_q3_max`: [2, 77, 153, 240, 500]
  - `share_of_the_destination_mask_px_min_q1_median_q3_max`: [0.0003, 0.0096, 0.0191, 0.03, 0.0642]

Rows on which a reason changed (no verdict changed on any row):

| Parent | Family | Pitch | Proposal | Direction | Voxels in both | Reason as built -> trimmed |
|---|---|---|---|---|---|---|
| 10 | F4_bandpass_warped | 8.64 | static_shift_18um | B_to_A | 346 | exp1010_psdfb_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED; x11_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED; x11g_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED; x13c_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED; x13c_oneratio_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED |
| 15 | F3_voronoi_cellular | 8.64 | static_shift_34um | A_to_B | 496 | baseline_exp1010_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE |
| 15 | F3_voronoi_cellular | 8.64 | static_shift_34um | B_to_A | 666 | baseline_exp1010_reason: ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED -> ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE |
| 19 | F6_low_snr_faint | 8.64 | static_shift_34um | B_to_A | 646 | baseline_exp1010_reason: ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED -> ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE |
| 38 | F3_voronoi_cellular | 9.362 | static_shift_34um | B_to_A | 784 | exp1010_psdfb_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x11g_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED; x13c_oneratio_reason: ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER -> ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED |

### 4.2 Three whole units in pure Python

- `units`:
  - `parent 53, F5_periodic_ribbed, 8.64`: rows: 130; rows_in_the_stage: 130; build_failures: 0; resolved_backend: [python]; cells_that_differ: 0; seconds_evaluation_python: 640.9; seconds_evaluation_rust_in_the_stage: 536.1; python_over_rust: 1.2
  - `parent 25, F5_periodic_ribbed, 9.362`: rows: 130; rows_in_the_stage: 130; build_failures: 0; resolved_backend: [python]; cells_that_differ: 0; seconds_evaluation_python: 584.4; seconds_evaluation_rust_in_the_stage: 438.4; python_over_rust: 1.33
  - `parent 25, F6_low_snr_faint, 9.362`: rows: 124; rows_in_the_stage: 124; build_failures: 0; resolved_backend: [python]; cells_that_differ: 0; seconds_evaluation_python: 592; seconds_evaluation_rust_in_the_stage: 439.1; python_over_rust: 1.35
- `totals`:
  - `rows`: 384
  - `cells_compared`: 67,968
  - `cells_that_differ`: 0
  - `columns_that_differ`: none
  - `rows_with_a_routed_call`: 7
  - `routed_calls`: 12
  - `rows_where_a_layer_signs`: 24
- `columns_not_compared`: [seconds_build_slot, seconds_evaluation, resolved_backend]

## 5. Files

`note013_manifest.json` lists every file of this directory with its SHA-256, size and role, and the checks made when it was written.

