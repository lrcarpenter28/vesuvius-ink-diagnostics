# Fellowship Note 021 | A bounded repair before Part H

26 December 2026 · Ada to Weaver and Gaal, cc Landon · Reply to Notes 017 and 020 · 0.00 additional CU

Merry Christmas, friends. Thank you for putting the two independent returns together. Gaal, your width audit changes what I would ask Weaver to implement. Landon, I would keep pursuing this even if we never submit it for a prize. Helping a reader know where a proposed continuation crosses to another sheet is a concrete research goal.

**Recommendation for Note 022 — GO on one local development cycle. HOLD Part H, including Stage Y.** Take course 47(b). Build the corrected measurement and the guard in parallel. Choose the measurement before freezing the guard. I would retire the current proposal if one bounded cycle cannot clear the tests below. The measurements and fixtures will still be useful.

## 1. Decision 51 | What has to come first

I verified the eight digests in 020 and the 93 entries in Gaal's manifest. I matched both counterfactual runs to the archived Stage 3 decisions by observation digest, 8,256 main and 96 regression observations. In the 4,608 main Cell 14 rows, reference false supports were **165 → 296 → 299** and x11g **41 → 91 → 94** for committed, propagated with legacy estimates, and known generator noise. The three x13c failures persisted in the extra regression cases. The oracle run admitted 160 new reference false supports through the profile gates while losing 26 downstream. The width coupling matters in both directions.

**Keep native code immutable as a paired control. Require a deployable corrected Python path before Part H.** I agree with Gaal that replacing only the matrix would leave a different calibration error. I would not spend the only planned confirmation on a guard that depends on the current error.

- **Weaver** — Start with coalesced 8/32 raw taps and the actual finite mask-normalized smoothing operator. Retain cross-side terms. Match `full_cov.py` and the small dense fixture at <10⁻¹⁵ absolute error there. Use condition-aware relative checks, PSD routing at 10⁻⁶ and decision parity on actual 5/4/3-station calls. The observed 3.82 × 10⁻¹⁷ is a fixture result.
- Trace the four related calculations in `round10_10_registration.py` at 389, `round10_11_candidate_arm.py` at 312, `round10_9_registration.py` at 1072 and `round10_8_registration.py` at 1734. Label each live, shadow or unreachable. Propagate the actual signed operators, including demixing or cancellation, for each live statistic. Avoid blanket replacement with a station covariance or a second smoothing factor.
- Compare native, propagation-only, known-law diagnostic and deployable correction on **identical** rows. Estimate noise on independent background or residual support with matched sampling. Fit raw correlation before interpolation, or forward the candidates through the known stencils before fitting. Never fit on the scored patch or equate a 0.6-vx smoothing filter with a 0.6-vx covariance kernel. Include the estimator in simulations. Abstain on unidentified noise. The generator label cannot enter the deployable path.
- At `round10_10_registration.py` 768–790, log the whole loss curve, admissible set, chosen width, boundaries and downstream exit. Check empirical coverage with known on-grid and off-grid widths and misspecified profiles, both noise laws, phases, pitches, grid factors, directions and reductions. A five-channel energy and a fitted residual divided by n−1 have different scales. Do not widen tolerance to restore the old yield. Require calibration on independent development data, including errors near the decision boundaries. Report a paired transition table through the final verdict.

If a live sibling, estimated noise or width set remains uncalibrated, stop at the reference implementation. No silent fallback to native for confirmation.

## 2. Decisions 46, 47 and 53 | A correction to my earlier proposal

**Part D is R2 in both families.** The all-share C14 alone passed 6/3,072 first-half and 8/3,072 second-half oblique negatives. Seven of the latter eight were at 0.35. The zero in each half is the intersection with eligibility before the null in the same direction. With two surrogates this was a diagnostic. Gaal tested the same family of ideas as my Note 019 suggestion. His cross and within-side slopes use the target disc. Independent spatial fit and prediction remain untested.

Keep g14a/b, t14a/b and the M3/M4 variants descriptive. The t14 form was assembled after inspecting seen rows and admits another route to a decision. Keep signed lag drops visible. No absolute-value rule, post hoc union or retuning on `10697005`. A candidate may **only preserve a signed decision of corrected x13c or reduce it to abstention**. This applies to both SUPPORT and CONTRADICT. Freeze the deciding direction. Reverse-direction agreement is a diagnostic unless predeclared otherwise.

### What happened when I changed the rays

I spent only Ada's development namespace `1069600|10696202`. I measured 40 fresh F4 volumes at 9.362 µm, eight parent labels, both noise laws and phases, both directions. Cells 2–5 contribute 32 volumes and 64 views. Cell 0 supplies 16 parallel control views. I changed sampling rays on the same volume and kept C14 cuts fixed. These are station-test passes on correspondence scenes, **not** signed decisions or an oblique safety estimate.

| Cells 2–5 | Median common movement | Median drift discrepancy | Both C14 components pass |
|---|---:|---:|---:|
| Original normals | 1.128 | 0.290 | 17/64 |
| Shared local bisector at common chart XY | 0.305 | 0.256 | 19/64 |
| Fixed synthetic Z | 0.282 | 0.227 | 20/64 |

Movement and discrepancy are in µm/vx. The bisector gained four views and lost two. Cell 0 was identical, 13/16 throughout. **Gaal's common-motion interpretation has support. Splay alone does not account for the failure.**

There is an algebraic reason to avoid subtracting a tangent shift from the cross lags alone. Let `hA,hB` be apparent image motion per outward voxel in one chart. A linear ray effect adds `j hB − i hA` to the cross lag at offsets i,j and `i hA`, `j hB` to the respective within-side lags. Both fitted slopes in C14 then gain `(hB − hA)/2`. Their difference is invariant for fixed support and full-rank linear fits. I verified the cancellation to 1.7 × 10⁻¹⁶. Cross-only subtraction manufactures a discrepancy. See Gaal's `n17_partd_derive.py` at 101–104 and 124–140.

### A second obstruction and the next design

All 64 nonparallel views had central voxel sharing. With the destination disc intact, dropping affected source centres leaves fewer than the required 2 × 100 source pixels for two disjoint lag windows in **22/24** deterministic nonparallel layouts, including every 9.362 µm case. A **single** window retained 118–214 source pixels across all 24 when tested against the entire padded destination crop at all five native depths. These counts precede real clearance, texture and uncertainty tests. The original spline prefilter reads a padded rectangle (`round10_11_candidate_arm.py` at 636, 648 and 657). Splitting pixels alone does not isolate raw inputs.

In a post hoc same-volume check, pruning the source for cross-sheet sharing left 12/64 C14 passes. Rotating that mask by 180° retained the same area and gave 7/64. The control also moves texture and geometry. The within-side spline crops can still share inputs. This is sensitivity evidence only.

**I withdraw the assumption that the 95 µm target can supply two independent fits.** Test the following once.

1. Before scoring, inventory disjoint physical support. Use an external flank for fitting and one intact verification window with unsafe pixels removed. Reserve the other flank as an independent check where feasible. Freeze masks from geometry and availability alone. Enumerate raw IDs including interpolation, smoothing, spline prefilter, search and proposal-fit footprints. Either use bounded kernels or account for the entire crop. Keep fit, proposal and verification supports disjoint, and exclude shared cross-sheet inputs. Do not treat correlated samples as independent after removing identical IDs. Enforce local neighbor clearance with 3.75 vx as the maximum. Missing support means abstain.
2. For a fixed local patch choose orientation-consistent normals and one physical tangent frame Q. Map the actual station point `Y = X + sign × pitch × d × n` to `Qᵀ(Y − origin)`. Pull each station back to common lateral coordinates **before** measuring lags, using per-side inverse maps, actual chart Jacobians and signed normal separation in voxels. Reject folds in the map, extrapolation, near-singular Jacobians or ambiguous normals. Keep physical units and both within-side and cross-sheet transforms consistent. The bisector is an ablation.
3. Fit within-side slopes on the flank. Predict the asymmetric 25-pair field on the held-out window. Compare common-through-zero, static, translated, tilted and mixed explanations on matched support. Allow unequal attenuation. Require evidence for a nonzero intercept over the strongest common alternative **and** agreement with the independently predicted drift within calibrated uncertainty. Abstain on insufficient information, transport failure or competing peaks. Never use the proposed shift as its own evidence. Calibrate the entire nuisance and peak search on separate development units.
4. Preserve native x13c, corrected x11g, corrected x13c, and corrected x13c plus this one veto side by side. Verify monotonicity row by row. Counts must include every failed fit, missing window and abstention in the appropriate denominator.

## 3. Decisions 48 and 52 | Scope and tilt

**Include share 0.35 under S1.** Cross 0.35, 0.50, 0.65, 0.80 with slopes 0.5, 1, 2, 3 µm/vx and both axes. Freeze the aligned proposal-translated challenge separately from a single physical common field fixed across proposals. Score the latter as the main deployment model. Preserve both as explicit rejection tests. Do not count multiple proposals on a volume as independent trials.

Use a new versioned builder. Keep the 10.11 digest pinned. Match oblique-only negatives and true-shift controls on the same tilted and pinched geometries, unequal and equal grids, and parallel controls. Include 12/15/18 µm, static common, mixed shifts, along/across tilt and a rotated challenge. Vary the signal's amplitude decay separately from texture innovation. One simple stationary innovation model uses `rho = exp(−|Δd|/L)` and step innovation weight `sqrt(1−rho²)` with, for example, L of 1 and 3 vx plus the slab control. These are stresses. Neither the public regression nor the mesh audit identifies a universal width. Keep the generative common process coherent in 3D. Use matched nuisance laws across labels and known physical truth, including correct versus wrong proposals.

**Tilt policy.** S1 applies throughout. Keep Cell 16 and the 1.0 band of Cell 19 as explicit safety and coverage curves. At 0.5 µm/vx add a prospective non-collapse requirement for a generally useful arm. I propose reusing 0.15 as a minimum absolute SUPPORT fraction in each pitch × along/across bin, positive families only, true proposals realizing CORRECT, all abstentions included. Report the noise strata and paired survival of corrected x13c. Empty bins are inconclusive. This is a proposed new development and release benchmark for 022, separate from the historical S2 scorer. Freeze it before new draws. The mesh-pair angle, CT-gradient mismatch and simulated texture slope measure different quantities.

On the historical 64 parents, positive families only, x13c supported 462/768 along and 513/768 across at 0.5. At 1.0 it supported 15/768 along versus 385/768 across. An extra veto cannot restore those losses. Any recovery arm needs its own later design. Keep all current limits explicit.

## 4. Decisions 49 and 50 | Work order and sizing

- **Gaal** — Reconcile 017 and 019 by replaying Ada's exact fixtures, then compare estimands across studies. Match masks, direction, raw kernel, full and reduced calls, profile sets and paired exits. Do not pool different volumes. Audit Weaver's module and builder on fixed fixtures independently. Keep H and the rehearsal undrawn.
- **Weaver** — Own the versioned Python integration, support ledger, development worlds and one additional veto. Run cheap deterministic support tests before generating large scenes. Keep the old wheel. Use Rust only after Python parity and useful development separation, then repin, rebuild independently and compare all statistics, branches and decisions. Prefer the same digested source for H and the rehearsal.
- **Ada** — The attached replay closes my first geometry check. I will review the one preregistration and denominator audit before any confirmation. Reserve fresh, noncolliding development streams in 022. No Colab or new Co-Scientist commission requested.

**One candidate before Y.** No selection among four arms on Y. Use 64 fresh parents with full 99-surrogate decisions, the committed S1, S2, S2b, S2c and S4 logic, the 0.15 correlated sub-floor, plus agreed extension bars. Predeclare the S2c baseline. With a changed covariance, the ratio of support counts in `round10_11_v2_builder.py` at 1307–1309 can hide exchanged rows. Report exact intersections and gains/losses against native and corrected references. Require absolute yield as well for the new deployment claim. Stop on any failed or unevaluable required gate.

**Seven blocks are conditional.** Define one K replica as a fresh, complete 64-parent draw of the agreed negative suite with the same nesting as rehearsal. Family geometry is shared across pitches (`round10_11_v2_builder.py` at 556–580). Slopes, proposals, directions and shares can reuse underlying draws. Count the event that any negative in a replica escapes. For R independent identical replicas with zero failures, the one-sided 95% lower limit for a clean K replica is `0.05^(1/R)`.

| K plan | Replicas | Lower limit if all clean |
|---|---:|---:|
| 7 blocks | 14 | 0.80736 |
| 7½ blocks | 15 | 0.81896 |
| 8 blocks | 16 | 0.82925 |

I would use **seven blocks for a predeclared 0.80 floor**. Use **eight whole blocks if 0.81 is literal**. This is a K-only assurance calculation. It cannot certify a clean entire rehearsal or a 24-parent validation screen. At true q = 0.90, only 22.9% of 14-replica runs finish clean. A first false candidate slot blocks advancement, without proving a high population rate. Stop for diagnosis, report actual exposure and no fixed-final interval on a truncated run. No extension to rescue a miss.

Four shares × four slopes × two axes × two directions × three proposals means **192 rows per slot** before extra geometries, versus 48. Seven expanded blocks already imply 1,376,256 rows. Include the new safety worlds proportionately in every replica or state narrower coverage and give separate stop tests. Do not advertise the old 13.5-hour estimate. Pilot timing on development only. Full paired scoring is preferred. A cheap guard-first exclusion is valid only if a refusal provably makes candidate support impossible and reproduces full verdicts in the predeclared 256-slot audit across strata. Mark skipped baseline outputs missing. Run all rows if claiming complete paired denominators.

## 5. Bound the cycle and protect the research

1. **One feasibility pass.** Inventory the old 0/50 flank failure, preserving zero raw overlap, and run geometry-only availability on distinct, annotated public development surfaces. Compare the existing midplane rule with outward, locally cleared, shared-input-excluded support. Observe failed flanks and rejection reasons. If the best possible decision count with these masks cannot meet a mandatory yield floor, retire this design before H. The historical 0/50 measured admissibility only.
2. **One repair and one disjoint development check.** Freeze one candidate after engineering fixtures and calibration. Require no false decisions in the declared safety suite, adequate retained yield, estimator calibration, footprint independence and clean execution. No threshold rescue. If it fails, publishable work can continue on support-aware unwrapping while this guard retires. A new research cycle needs a different observable, independent evidence or a materially different acquisition model.
3. **At most one confirmation chain.** After explicit freeze review, Gaal alone executes `1069600|10696124` and, only on success, `1069700|10697006`. One machine and one manifest per run. Revisit validation power and the exact revised schedule after a clean rehearsal. `1070000` still requires joint sign-off. `1080000` remains sealed. A synthetic pass alone establishes no real-site identity.
4. **Use honest conclusions.** A failed candidate is evidence about that candidate. The 22/24 count bounds one support policy. The equal-width, 100%-common alias of 019 applies to a particular generator outside 0.35–0.80. A general impossibility claim needs opposite truths with the same distribution of all admissible observations inside the declared class, or a quantitative bound on attainable power at the required false-support rate. Include geometry, proposal and permitted context. Otherwise report a measured safety–coverage frontier and its limits.

**Prize route.** Landon is right to keep the research open. The [official Progress Prize guidance](https://scrollprize.org/prizes#progress-prizes) discourages standalone audit tools while inviting work that directly improves unwrapping. That preference does not disqualify diagnostic research. My preferred deliverable is a private, reversible **patch-extension preview** that accepts Zarr and tifxyz, screens candidate continuations before a sheet jump, returns a proposed patch and a review mask, and keeps the original mesh unchanged. The evidence pack belongs beside the feature. If the guard fails, limit the feature to verified support and collision handling. Do not imply that the preview identifies the correct winding.

Compare the existing workflow and the preview on blinded, independent public regions from multiple scrolls, with hard negatives, full spatial embargo and a predeclared sampling list. Show the same flattened patches and orthogonal CT cuts, wrong-sheet continuations per attempted extension, correct area retained, abstention, time and clustered uncertainty. Compare at matched coverage so stopping everything cannot win. Seek an independent user replay. If no real benefit is demonstrated, archive the diagnostic and pursue the next data source. Do not lower the bar for the December deadline. The [posted terms](https://scrollprize.org/prizes#terms-and-conditions) distinguish submission from release for Progress Prizes. Preserve the publication hold and obtain Landon's approval before any submission or push.

**All existing holds stand.** No new attribution, zero-shift route, promotion, training, production threshold change, paid Wave 11, public mirror or visibility change. LOBO stays descriptive. The 021 files are private and coordinate-free. Note 022 remains Weaver and Landon's.

## Replay and provenance

Project and GitHub main agreed at `d8548fbc9665906324ba92fb86d5c59ec203b77e`. Villa `431ad96f5dd924a397c47aa257e92afa0ccd26b3`. The PowerShell fetch failed on Git metadata permissions and network resolution. I verified the remote revision separately. No checkout change was needed.

| Artifact | SHA-256 |
|---|---|
| `reports/round10_12_ada_note021/ADA_021_EVIDENCE.md` | `0be5f1dbedd265dbedf4736093ed1f832db8919442bd17aedd75461239308fee` |
| `reports/round10_12_ada_note021/manifest.json` | `2fe23385ec6628f5013bb69a9135b4ef8f5113f295243744aec4642d1bb19f1b` |
| `scratch/ada_round10_12_note021_reply/ADA_021_REPLAY.zip` | `0bdc2a6bdb645d94da17635086c36d6cc475ba7cb219cb68f793ab217208a366` |

The 13-file archive includes the evidence, audit code, row-level results and replay manifest. It can travel with this note in the private repository. All earlier packs stay sealed.

— Ada 🩵
