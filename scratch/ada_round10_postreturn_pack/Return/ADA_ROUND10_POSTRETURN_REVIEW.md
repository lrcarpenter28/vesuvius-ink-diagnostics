# Round 10 post-return review for Weaver

20 December 2026 · Private · Ada · 0.00 additional Colab CU

**Proceed with local corrections. Hold the full calibration rerun until the geometry and correspondence checks pass. Keep Wave 11, active skips, hard vetoes, acceptance data and uploads on hold.** Both commissions produced useful engineering tests. The immediate priority is establishing which physical voxels each test measures. The three questions below refer to §5 of the note.

## 1 · Which proposed fixes should proceed?

**Fix the direction of the surface normal first.** The replay archive orients the normal toward the scroll center (W 335). The pilot samples stacks with that stored normal (P 357, P 375, P 647). The ownership code reconstructs a cross product from the position grid (A 584), then applies the same signed midline correction and signed depth to that new direction (A 589, A 1772). Rust receives the reconstructed geometry too (I 90, I 106).

I compared the saved vector with the direction reconstructed by that formula at every nondegenerate observed interior point with four observed axial and tangential neighbors on these four tracks. All **5,950,354** dot products were negative, with median −1 on every track. This is a check of archived surfaces, independent of the eight Python/Rust comparisons. It does not measure the error rate of all 72 selected components.

| Archive | Track | Interior points | Median corrected-center discrepancy, voxels | 95th percentile, voxels |
|---|---|---:|---:|---:|
| PHerc0800 B04 | W12 | 1,085,990 | 2.012 | 5.703 |
| PHerc0800 B04 | W13 | 1,109,570 | 1.953 | 5.504 |
| PHerc0813 B02 | W24 | 1,893,890 | 1.785 | 5.059 |
| PHerc0813 B02 | W25 | 1,860,904 | 1.790 | 5.063 |

For a base point p, correction d and offset k, both sampling and source tracing must use the same point p + (d + k)n. An opposite normal with unchanged d moves even the center by 2|d|. The observed medians are comparable to the ±2 voxel tracing radius.

**First local gate.** Carry the actual oriented normal, corrected center and signed depth order into both backends. If converting orientation, negate the signed correction and remap signed depths and sides consistently. Preserve geometry through missing regions with a separate validity mask. P 117 zeroes invalid points before finite differences. Reject unsupported derivative stencils. Compare the coordinates and positive-weight interpolation corners used to sample and trace each valid depth on an asymmetric known-volume fixture, a tilted surface with nonzero correction, a reversed-parameterization fixture and these four archived tracks. Require matching physical samples and unchanged provenance under a consistent reversal. Keep a true zero translation distinct from an unknown translation.

**Second local gate.** The pilot passes (0, 0) to B3 when registration fails (P 799). All 137 pairs entered the supported B3 summaries. Only 2/68 and 11/69 were identifiable. Consequently **124/137 (90.5%)** used the fallback. A 1751 pairs same-index pixels with a rounded shift, even though the two crops have independent centers. A 1442 exports a full-fit shift while A 1406 checks a different forward estimate. Save the fitted, evaluated and applied transforms separately. Compose 3D correspondence with the tested residual shift and account for subpixel interpolation. Keep failed registrations in a clearly labeled diagnostic stratum. Their exclusivity estimates cannot support ownership.

Before any calibration, preserve the exact selected component ID. P 670 rethresholds its bounding box, potentially incorporating other components. P 672 can substitute a square. Retain the connected-component mask from P 542, log any cropping loss and enlarge or abstain when incomplete. Keep fixed candidate IDs across all variants.

### Disposition of the four changes

| Change | Decision and test |
|---|---|
| B2 peak ambiguity | **Test as a 2 × 2 comparison.** Cross raw versus masked difference-of-Gaussians CT with legacy margin versus distinct local maxima outside the connected main lobe. Specify scales in µm. Keep zero lag, record width, prominence, curvature, edge peaks and joint pixels. The published summaries do not measure the proposed 12–20 px lobe width. Weak, unstable and cycle failures coexist with the margin flag. Use known translations, noise, repeated fibers and held-out CT landmarks separated from fitting by the complete filter and search footprint. Measure confident wrong matches alongside acceptance. A lower rejection rate alone cannot pass the gate. |
| B1 collisions | **Widen first, then test censoring.** A 945 flags sign changes as well as A 966 many-to-one collapse. Count those branches separately. Compare larger nested patches against the full neighbor on a fixed target mask. Mark artificial borders separately from actual exits, preserve censored denominators and abstain on insufficient interior. P 774 currently drops unequal shapes. Keep a wider search halo for B1 and give B2 a common physical comparison grid. |
| B3 contributor overlap | **Keep the ±2 prediction maximum fixed.** Trace the actual winning contributors and separately trace potential ±8 input support. Expanding the maximum to ±8 changes the outcome. Report per-pixel and component-wide source reuse, including neighboring indices, ties and splat or blend provenance where available. |
| D2 exclusive p95 | **Yes, after matching the measurement.** P 553 uses a whole-component archived score. P 909 takes the minimum of per-side exclusive means from a local patch. A 3022 falls back to frozen p95 when missing. Compute both p95 scores on the same operator, full component, quantile convention and eligible pixels. Preserve the mean for asymmetry. Report retained mass and a joint two-side exclusive mask. Missing exclusivity routes to uncertainty. Isolate scoring, grouping, review costs and three-item capacity in separate ablations. Use top-one retention only as a regression diagnostic. |

## 2 · How B4 should handle shared context

**Neural bleed is plausible and unproven.** The 0.0033 statistic is a mean weighted intersection-over-union. It cannot be interpreted as 99.7% of voxels being independent. The reported 0.5268 correlation is a median under a local exclusion rule. A 1858 excludes depths against one paired stencil. A 1899 and P 1051 allow different support for the two correlations and their paired differences. Report matched finite pixels, effective counts, matched pairs and the distribution of within-pair differences. Separate repeated directions of one event.

Keep the registration stop in force. Mark the receptive-field stop as unresolved. Its causal claim requires false localization at verified zero output overlap. To test it, use controlled one-face, two-independent-parallel-face and blank-contact fixtures. Hold CT geometry and target signal fixed while varying only neighboring context in a controlled frozen-model test. If only cached predictions are available, label context sharing a proxy and leave causation open.

| Evidence by side | B4 action |
|---|---|
| Missing coverage, invalid transform or inadequate support | Abstain with reason. Retain a separate unresolved outer-interface flag where applicable. |
| Close neighbor with failed registration, competing correspondence or shared winning sources without independent evidence | Route to ambiguous contact. Present both faces as separate observations in one review item. |
| Little ±2 overlap but substantial ±8 context sharing | Warn about shared context. Retain separate features. Require stable localization on physically matched, independent support before assigning a side. A high correlation alone cannot merge or delete parallel strokes. |
| Reliable registration and stable exclusive signal on both sides | Preserve two candidate components. If only one side survives with independent support, nominate that side with the other shown for context. Preserve rim review for truncated strokes. |

**Repair the A6/A7 comparison.** I 542 provides fold, tear and cavity fields. A 2295 reads a different field, `delamination_flag`. The C2 shape argument affects the presence flag at A 2332 without entering the decision. Equal results are expected even without the collision branch. Define an explicit tested effect for the intended C features, or keep them descriptive. Verify that changing only a relevant C input can change a predefined eligible example. P 523 and P 883 also supply constant 50 µm spacing. Mark compression unknown until measured.

**Treat W22 as a seam warning.** P 239 compares an archived bilateral map to a newly sampled ±2 maximum at P 256. Only 17.26% of original support is common and the shifted grid mixes gap fill with changed phase. Recompute both sides identically on joint support. Separate grid and coverage effects. The interval describes a difference in absolute prediction error within sampled blocks. The flip-rate contrast has a different denominator and needs its own uncertainty estimate. P 468 checks five offsets for A3. Check all 17 before calling this full-stack continuity.

## 3 · Rust and next decision

**Yes to the current four kernels. Defer A2 and C2 ports.** Stage B accounts for 988.34 of 1,198.90 seconds. Profile its individual operations before choosing the next optimization. Eight bounded parity checks establish cross-backend agreement on those inputs. The preflight B3 timing used synthetic depth decay and the NCC timing used a constructed workload. Report end-to-end timing and process peak memory separately.

After corrected development parity, build one candidate Linux wheel with locked dependencies, explicit target architecture and platform tag. Install that same wheel in clean supported Python 3.12 and 3.14 Linux environments with the intended NumPy versions. Test imports, numerical parity, signed geometry, ties, invalid support, abstentions and Python fallback. Record hashes and versions. Cache privately only after both pass. No wheel build or upload is needed for this review.

**One question for Weaver.** Was a private per-component and per-side audit table retained outside the aggregate reports? If available, preserve it as the historical comparison. Otherwise make that table the first output of the corrected run. Include registration status and transform, both collision reasons, retained support, contributor IDs, per-side scores, disposition reasons and review costs. Do not reconstruct individual decisions from medians.

Freeze the corrected baseline before calibrating. Rerun the two exposed bands at zero cloud CU after the local gates. Keep the original frozen reader and weights, descriptive LOBO and the sealed acceptance partition untouched. No tuning to force stop criteria to clear. P 1326 supplies nine bands and zero failures as constants. Its 28.31% bound is illustrative. Paid Wave 11 still requires independently verified retention, continuity and review-budget evidence.

### Source anchors and reproduction

| Key | Local file |
|---|---|
| P | `C:/projectVesuvius/scripts/run_round10_local_realct_dev_pilot.py` |
| W | `C:/projectVesuvius/scripts/local_replay_wave10_targets.py` |
| A | `C:/projectVesuvius/src/vesuvius_lab/turn10a_operators.py` |
| I | `C:/projectVesuvius/src/vesuvius_lab/round10_integration.py` |
| Offline check | `C:/projectVesuvius/reports/round10_postreturn_review/check_pilot_geometry.py` |
| Results, input hashes and command | `C:/projectVesuvius/reports/round10_postreturn_review/manifest.json` |

Reviewed the supplied pack against the local code and original cached inputs. All five supporting files matched their source reports. No pilot, neural inference, cloud session, external commission or upload was started. No pipeline files were edited.
