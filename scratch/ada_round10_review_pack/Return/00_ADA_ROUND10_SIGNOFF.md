# Round 10 review and sign-off

**20 December 2026 · Ada to Landon and Weaver · Private**

**GO for two parallel design commissions using the two replacement prompts. HOLD the original calibration claim, hard vetoes, active scientific skips and paid Wave 11.** The work establishes valuable engineering failure cases. Zero unread letters have been established. No repeat of Wave 10 on Colab is warranted.

Send only the corresponding standalone prompt to each design session. Leave the original packet, labels, private evidence and this note out of the commissions. The two tasks can proceed while the local controls are repaired. Review proposed operators in priority order **B → A → D → C**. For execution the planner must precede inference.

| Commission | Scope | Why together |
|---|---|---|
| 10A | B, ownership and uncertainty · D, review selection | Grouping must preserve uncertainty about which surface owns a mark. |
| 10B | A, placement and continuity · C, substrate and morphology | Both require correct support and physical geometry. Keep prediction-derived morphology downstream of acquisition. |

Both prompts define the same `round10.v1` record. Have one local integration owner reconcile schemas and test one synthetic bundle through both returns. Freeze one combined challenger on development data before opening any acceptance result.

## 1 · Correct the record before freezing Wave 10

**Withdraw the claimed positive-versus-negative calibration.** I reproduced the selection on the hash-matched control bundle, checked the unsealed shuffle key and inspected both saved Stage C masks. In L 2292 no center meets the negative criteria. Every score becomes −1, and argmax silently selects the first element. Reflected filtering followed by clamping changes the positive window too. Both panels show substantially the same labeled feature.

| Original panel | Evaluated pixels out of 214,369 | Ink-labeled pixels | Ink / evaluated | Ink points in central nominal 2 mm square |
|---|---:|---:|---:|---:|
| SITE_03 | 184,759 (86.19%) | 56,642 | 30.66% | 25,104 |
| SITE_07 | 170,198 (79.39%) | 60,936 | 35.80% | 22,455 |

The crops share **182,422 pixels (85.10%)**. Of 109,515 in-bounds 463 × 463 crops, 37,920 have at least 95% evaluation coverage. The minimum ink count in that eligible set is 35,203. No change of seed can yield this negative here. The larger count in SITE_07 is real. L 2418 and L 2428 supply ground truth to a panel titled “Orig CHAMP” at L 1907.

Keep the locked reads as historical observations. The two reviewers agreed on the feature category for both panels. One differed on continuity. Agreement on continuity across all ten was 5/10. The shared candidate-or-uncertain set was 08 and 09, and the second reviewer also marked 02 and 05 uncertain. These are two model reads on selected and partly overlapping images. The counts describe agreement, with no validated estimate of detection accuracy or radiometric equivalence.

**Remove the rule that a bright band contradicts ink.** Even a valid negative pair could not establish that proposition. The viewer maps the reference foreground’s 98.5th percentile to white (L 1781, L 2088). For the PHerc0800 panels that threshold is approximately 152.21 on the 8-bit scale. Across the central nominal 2 mm square pooled over offsets −1, 0 and +1, 2.26% of SITE_08 interpolated samples render white, while 0.156% of nearest stored samples hit 255. SITE_09 gives 3.64% and 0.012%. These distinct measurements illustrate why a white display cannot identify detector saturation, crust chemistry or ink. Preserve a high-attenuation warning. See the project anatomy guidance at S 181, S 330 and S 341.

| Site | Working disposition for development |
|---|---|
| 01, 02, 05 | Cavity and compression stress cases. Verify which accepted 3 mm tiles actually contain the annotations before claiming fold-classifier misses. A quiet prediction cannot certify ink-free tissue. |
| 10 · W12/W13 | Strong shared-response case. Review both faces together. Fused anatomy and a unique owner remain unproven. |
| 06 and 09 · W6/W5 | Plausible coupled rim and patch. Keep both components linked for review. Show each neighbor separately before asserting a single delaminated sheet. |
| 04 · W25 | The wedge is a coverage gap with recovered CT and lower prediction there. W24 is an important missed comparison. Both CT registrations fall below the draft's 0.10 warning setting. Retain ambiguous contact and rim review. A sole cause and exact flake identity remain open. |
| 08 · W13 secondary | Separate unresolved interface feature. Keep it accessible independently of the W12/W13 group. Broad outer CT medians show material in the field. Establish the local sheet path through the feature before claiming ownership. |

## 2 · Quantitative corrections from the cached replay

- **B00 is a useful positive result for the shadow gate.** The first two cached coarse scans have maximum zero. G 313 turns an empty foreground into all ones. R 1994 then rewards fill and uniformity. Eight zero probes still produce a winner at R 2042. All 42 replayed splits failed at the area check. Report **42/42 would skip on local replay plus 0/389 from original reported controls and valid bands**. L 753 hardcodes completeness. Label this mixed provenance and avoid estimating false-discard risk from selected cubes.
- **Plan agreement has a defined scope.** All ten counts and nine comparable valid-band arc lengths matched. L 632 and L 636 do not verify identical historical origins. L 569 sorts rounded intactness scores, whereas T 640 uses a dispersion term after the first pick. B00's maximum is consistent with first selection. Persist actual greedy order during selection. The recovered track counts match, but PHerc0800’s local winner was W13 at 0.83093, versus original W12 at 0.81095. Keep the localization and report ranking instability.
- **The cap causes gaps on smooth guides.** At the guide center, eight wide bands show 4–7 dropout runs, all eliminated in the uncapped simulation. Two-row placement still has gaps on 6/8 and improves the longest run on 5/8, with only 33–39 distinct cubes. This warrants a cost-matched trial. L 455 counts samples as intervals and uses mean spacing on a uniform-angle grid. Integrate actual adjacent distances. L 327 already differentiates by sample index, so L 1406 risks counting the arc step twice. Use a unit-plane test at two grid pitches and verify area against a triangulation. Keep nominal and Jacobian-weighted track area separate from unique tissue area.
- **Correct the shift claim.** G 565 anchors the original grid to the guide. L 2043 anchors the new grid to a global multiple of 192. Measured relative phases in Y, X were (+36, −16) for all 30 PHerc0800 replay cubes and (+96, −32) for 20 PHerc0813 cubes, mixed with 15 original-phase gap fillers at L 2178. The correlations support stability under those perturbations. W25's 0.9592 uses only 69.55% common mid-surface support. Cube seams and axial effects remain possible.
- **Zero reciprocal error is expected under this test.** L 1607 and L 1608 swap the same arrays and masks. For a unique optimum, reversing a symmetric correlation search returns its negative even on unrelated texture. Radii 29 and 27 with step two exclude zero and all even shifts on either axis. The promised refinement is absent. I reproduced the nine original CT peaks and reran every integer lag on the same projected frames. W6/W7 peaks at zero. W25/W24 and W25/W26 remain weak at 0.0681 and 0.0839. This sensitivity check supplies no new ownership labels.
- **Reconcile the denominators.** L 1705 reports absolute normal projection as 3D separation. My Euclidean medians on the same observed points are 48.27 µm for W6→W5, 52.74 µm for W5→W6, 34.69 µm for W12→W13 and 35.01 µm for W25→W24. The first crosses the proposed 45 µm setting. L 1559 includes all eight corners, including zero weights. L 1684 counts potential shells across the box before joint support. L 1695 uses a 6.5-voxel distance proxy. L 2380 unions both sides and L 2383 takes their maximum. Thus 88.1% cannot be attributed to W24 as source sharing. The Stage C neighbor p99 of 0.909 is also pooled. Keep the 44.72% directional shell proxy separate from actual contributing weights.

## 3 · Replace the immediate engineering checklist

1. **Control and viewer repair first (draft 121).** Select a different independently labeled block. Enumerate in-bounds windows by exact integer sums on the final crop. Require ≥95% evaluated area, full central-label coverage and exactly zero positive labels for an ink-free reference, with artifact status verified separately. Set the positive criterion before selection. Enforce physical separation and the embargo on full footprints. Return `NO_ELIGIBLE_CONTROL` for an empty pool. Recheck the exported mask and hash it with role, evaluated count and ink count. Test all-ineligible, edge, tie, overlapping and valid examples. Apply the same empty-pool check to L 1750. Never label unknown area negative.
2. **Keep the original panel version.** Regenerate fresh shuffled controls under new IDs with the corrected viewer. Use the same presentation for each blinded reader. Label ground truth separately on unsealing, show invalid areas explicitly, add cut lines, hide scan-pitch clues, label actual offsets and aspect, and preserve native detail with a separate smooth display. The 11 planes are irregularly spaced. If evaluating raw CT detectability, use multiple independent matched positives and negatives, a prespecified contrast measure, uncertainty by block and an equivalence margin. Until then state only what the reviewers observed.
3. **Persist replay and failure provenance (draft 118).** Retain private ordered transforms, pitch, anchors, masks, valid source weights, native and corrected positions, timing and selection order. Separate original, reconstructed and unavailable data. Use null and a reason on omitted stages. The locked four-file digest matches. Version the separate replay script too. Record the existing area ratios as 1.0121 and 1.0257 pending the area correction.
4. **Guard empty input conservatively (draft 119).** Replace the all-ones fallback with an explicit invalid or empty state for planning. Check read integrity and nearby support, retry missing data, and log the outcome. A zero median or a weak valid probe alone cannot authorize a discard. Keep the 0.01 cutoff and T9-A in shadow until sealed safety testing.
5. **Correct measurement before grouping (draft 120).** Rebuild center offsets, CT and prediction samples in the same two-tangent frame. L 1395 samples on the original frame, L 1668 moves points to the new frame, and L 1988 takes a different thin-shell maximum. Preserve side-specific maps and common full-stack masks. Separate the potential footprint from actual positive interpolation and winning-depth weights. Verify with identity, known even shifts, periodic fibers, unrelated noise, one missing neighbor and a shared-source phantom. Measure a reverse map built on the other surface, independent landmark error and ambiguity.
6. **Retest grid effects only where needed.** Use a phase relative to each original anchor, assert its realized displacement, and separate shifted-only from expanded-only and shifted-plus-expanded. Reuse cached shards where possible. Keep the physical field and full-stack support common. Log threshold crossings, component survival and edge distance. The B01 W7/W6 and B04 W9/W10 revisits are optional additional stress tests after the fixes. Both have already been seen and cannot serve as sealed validation. They need not delay the design commissions.

## 4 · Stage-0 split and paid-run decision

**Approve the split design conditionally. No sealed panel has passed this review.** The two prompt files replace draft B at 129, A at 139, D at 149 and C at 156. Retain all numerical settings as proposals until the development pass fixes them.

| Partition | Admissible use |
|---|---|
| Regression and development | Keep w058, exposed PHerc1447/0841 examples and all ten sites here. Freeze the old readings, including mistakes. Unread cases can test warnings and stability. They contribute no supervised ink labels. |
| Fresh calibration | Set gate bounds, abstentions, budgets, treatment of missing observations and the comparison plan without using acceptance outcomes. Keep neural, fusion and legacy score thresholds frozen. |
| Sealed acceptance | Independently verified fresh positives, tiny and truncated strokes, separate neighboring marks, ink-free cracks and crossings, cavities and folds. Exclude training and prior tuning footprints for every learned stage. Group the entire physical event, adjacent faces, overlapping source voxels, shifted views and halos. Require a scale-0 XY gap ≥ max(256 px, largest XY patch). Use a whole held-out segment or scan if provenance is insufficient. |

Before unsealing, hash the split, label guide, exclusions, seeds, complete code and weights, one baseline and one challenger. Lock an event matching rule, time budget including ambiguous cases, eligible area and minimum worthwhile continuity gain. Compare identical post-blend trilinear scoring. Count missing yields, capacity exclusions and skipped controls. Report outcomes by scroll with paired block-level uncertainty. Keep selection and coverage denominators visible. A union of adjacent tiles cannot increase the count of independent trials.

- **B and D** must retain verified events at matched review time while reducing false reviews per common supported area. Require the one-sided upper confidence bound on baseline-minus-challenger recall to be ≤2 percentage points for the prespecified protected populations. Track losses of small, truncated and adjacent distinct marks separately. Calibration failures stay warnings.
- **A** must improve tissue-backed continuous length per cost on both scrolls without excess jumps. Use time and bytes locally and a separate CU projection. Require a one-sided upper bound ≤1% on discarding usable units before activating scientific skips. No claim of zero population risk.
- **C** needs independently annotated aligned tiles, explicit mixed and unknown classes and measured retention at the same budget. Report fold sensitivity among all eligible cases, including those rejected upstream. Keep LOBO descriptive.

For planning, with zero failures in independent Bernoulli trials, the exact one-sided 95% upper risk bound is 1 − 0.05^(1/n). A single bound below 2% needs 149 independent units and below 1% needs 299. These illustrate scale for a binary failure endpoint. A paired recall difference needs its own paired interval. Predeclare family adjustment for multiple protected gates. If independent labels are scarce, record insufficient evidence and retain the frozen behavior. Revisions after unsealing require new acceptance blocks.

**Wave 11 stays on hold.** Once the local gates pass, deepen PHerc0800 and PHerc0813 on new matched, embargoed lower-zone blocks. Randomize uniform versus probe-guided selection at equal total cost. Compare corridor designs separately within matched locations. Keep named revisits outside the prospective denominator. No neural retraining, inferential LOBO, public release or additional Colab work is part of this sign-off.

### Evidence and reproducibility

This is an offline CPU audit of supplied reports, source, cached labels, CT and surfaces. I did not repeat neural inference or commission an external run. The replay script below is the reviewed snapshot. The original four supplied files and reader results were left intact.

| Key | Local source or artifact |
|---|---|
| L | `C:/projectVesuvius/scripts/local_replay_wave10_targets.py` |
| R | `C:/projectVesuvius/scripts/run_phase4_wave10_multiband_pilot.py` |
| G | `C:/projectVesuvius/src/vesuvius_lab/phase3_3d_scout.py` |
| T | `C:/projectVesuvius/src/vesuvius_lab/turn9a_operators.py` |
| S | `C:/projectVesuvius/external/villa/SCROLL_ANATOMY.md` |
| Checks | `C:/projectVesuvius/reports/round10_brief_review/verify_adjudication.py` |
| Results, exact command and hashes | `C:/projectVesuvius/reports/round10_brief_review/manifest.json` |
