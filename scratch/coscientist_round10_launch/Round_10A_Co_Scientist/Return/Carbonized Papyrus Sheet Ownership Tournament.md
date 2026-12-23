# Carbonized Papyrus Sheet Ownership Tournament

## You

# Co-Scientist Round 10A · Which sheet owns a response, and what deserves a review slot?

Design a falsifiable tournament for T10-B and T10-D. Prioritize B. The most important failure is losing real writing when sheets touch. Aim to show both sides of ambiguous contacts within a fixed review budget.

### Shared interface for both Round 10 commissions

Design a private research prototype for volumetric CT of carbonized papyrus, sampled at 8.640 or 9.362 µm per native voxel. A track is one estimate of a sheet surface. Consecutive track numbers do not establish physical adjacency. No unread letter has been established. All historical examples are selected, exposed stress cases with uncertain causes. The old purported positive/negative CT pair shared 85% of its field and both contained ink labels. Exclude it from calibration. Image brightness, a void, proximity or reader agreement alone cannot diagnose ink, mineral composition or sheet identity.

Use local arrays and synthetic fixtures only. Keep the existing prediction volumes, neural weights, fusion, preprocessing and legacy cutoffs immutable. No external data, uploads, cloud runs, coordinate requests or new model training. Work on eligible lower-two-thirds material only. Leave fixed 3 × 3 mm leave-one-band-out (LOBO) summaries strictly descriptive. No inferential tail probabilities, discovery flags, EVT extrapolation or text claims.

Use a common versioned record called `round10.v1` for handoff. Provide a typed schema and a tiny synthetic example. Unknown measurements are null with a reason. Unsupported pixels must stay masked.

- Per point, supply opaque block, track and sample IDs, pitch, 3D position in native voxel units in ZYX order, both tangents, oriented unit normal, mid-surface correction, signed depth offsets, CT and frozen prediction stack, masks for acquired data, valid sheet, valid interpolation and tissue, area in mm², source sample IDs and interpolation weights. Preserve the sign convention and transform version. Never use a missing sample as a measured zero.
- Per component, supply an opaque ID, footprint, area, neighboring track IDs including unknown sides, evidence and uncertainty by side, geometry flags, morphology features, exclusion reason, event membership, review disposition and costs. Keep acquisition decisions separate from downstream review decisions.
- Commission 10A owns B and D, which estimate ownership and nominate review events. Commission 10B owns A and C, which plan coverage, classify substrate and provide morphology features. A runs before predictions. C's CT-only substrate features are separate from its prediction-dependent shape features. B and D must work with optional C features missing. No downstream predictions or labels may steer A or CT registration.

### T10-B · Bidirectional ownership and artifact warnings

Wave 10 projects each target and usually checks just the next track, using the previous one only at the end. It takes thin-shell maxima, crops independently sampled arrays to a common prefix and searches shifts on a pooled activation mask. In one 4 mm box, nearest-projected prediction correlations were 0.559 on the overlooked side and 0.093 on the checked side. CT matching peaks on those sides were only about 0.07 and 0.08. Another pair shared a conspicuous response with correlation around 0.75. A third looked like a serrated rim bordering a patch despite global correlation around 0.30. One terminal track showed a separate bright feature near a void and no indexed outer neighbor. None supplies ownership truth.

1. Compare the legacy method, a both-sides-only change, and physically registered component analysis. Find neighbors in 3D on both sides including nonconsecutive and missing tracks. Use a consistent surface, midline correction and two-tangent normals. Separate signed normal projection, Euclidean distance and tangential residual. Detect projection collisions, fold-backs, track swaps and exits. Require independent matched tissue or landmark support. Probe beyond terminal tracks along the component's rays and matched surrounding tissue. Record an unknown outer side if these probes are ambiguous.
2. Make registration CT-only. Include zero displacement and both signs within a declared physical search region near ±250 µm. Use native-pitch refinement and log joint support, peak ambiguity, lag search size and out-of-fit residuals. Fitting the same symmetric correlation twice with swapped arguments can force zero inverse error. Construct a true reverse correspondence on the other surface and test independent spatial landmarks or held-out CT patches. Reject a weak, unidentifiable optimum. Test identical images, independent noise, repeated fibers and known translations including zero and even pixel shifts.
3. Distinguish geometric proximity, potential stencil overlap and overlap of positive-weight contributors to each actual per-pixel maximum. Trace signed depths, source voxels, interpolation weights, ties and crop blending under each method. Exclude zero weights, unsupported samples and imputed padding. Report both directional fractions and a symmetric overlap, using a common footprint. Compare ±2 and ±3 native voxels and a matched physical depth. Require support through the requested stack, normally ±8 voxels. Quantify how prediction agreement changes on exclusive sources. If no exclusive evidence remains, abstain.
4. Challenge bright rims, folds, thin interfaces and delamination with raw values, display clipping, local background, width, continuation into intact tissue and neighbor asymmetry. Keep material identity open. Compare against true truncated strokes, correlated independent parallel strokes, isolated tiny marks and a genuine feature on just one of two contacting faces. Use the old 40 µm cycle tolerance, 0.10 CT correlation, 45 µm separation and 25% sharing only as sensitivity settings. No threshold is validated. Define outputs for supported localization, ambiguous contact, insufficient support, unresolved outer interface and rim-adjacent review.

### T10-D · Event grouping and nomination

Wave 10 chose one top wrap per band. All nine winners cleared the 0.16 lane cutoff. A different wrap won on replay in one band. Several nearby features likely reflect shared observations. A separate component on one of the same tracks could be lost if the whole track is suppressed.

Design a graph or constrained alternative that groups components for review and retains the two faces with separate evidence. Compare simple spatial suppression, connected components and a method resistant to transitive merging. Test A–B–C chains where A and C are distinct, same-track separated marks and two true aligned strokes on different wraps. Avoid selecting a winner purely because a band exists.

Return zero to three items per band under a fixed total review-time budget. Charge extra views, ambiguous lanes and abstention review to that budget. Compare legacy top-one, top-K alone and B plus D at matched review time on the same frozen candidate universe. Report verified event recall, conditional loss of baseline detections, false reviews per common supported cm², unique events per hour, duplicate rate, inappropriate mergers, missing-neighbor rates and nominations excluded by capacity. Preserve every opportunity in an audit table. Count a retained ambiguous case only if a reviewer actually sees it within budget. Propose a one-sided 95% upper bound on paired recall loss against a two-percentage-point margin, with separate safeguards for truncated and small strokes.

### Evaluation and return format

Propose at least two competing mechanisms per assigned operator plus a simple baseline. State assumptions, units, equations, algorithmic complexity, abstentions and a counterexample for each. Rank the choices and recommend the smallest defensible implementation. Return deterministic Python 3.12 NumPy/SciPy reference functions, synthetic fixtures, pytest assertions, expected outputs, a paired ablation table design and a list of reasons to reject the proposal. Use seed 42. Aim for a 10 GB GPU or CPU streaming execution. Include run time, memory and I/O measurement code. Distinguish predictions about performance from measurements you actually made. Leave unavailable results blank.

Keep all historical panels and exposed labels in development. Group by physical event and source footprint, including neighboring faces, shifts, repeats and all derived crops. Keep calibration and a one-use acceptance partition separate. Exclude all learned-stage training footprints plus a scale-0 XY embargo of at least max(256 px, largest XY patch), accounting for footprints and halos. Require independently verified positives, small and truncated positives, separate parallel strokes and verified ink-free artifact blocks. Unknown labels stay unknown. Freeze the complete comparison on development data. Count abstentions, missing coverage and review burden. Use paired block-level uncertainty, report each scan domain and retain the frozen baseline if evidence is insufficient. No active skip or hard veto is authorized.

- Attached: `uploads/01_ROUND10A_OWNERSHIP_AND_REVIEW.md`

## Workbench

The deterministic Round 10A test suite is executing across both 8.640 µm and 9.362 µm synthetic scan domains; waiting for completion before compiling benchmark outputs and diagnostic figures.

## Workbench

The 23-test Round 10A suite and two-domain synthetic benchmark are executing; waiting for completion before inspecting the exact measured metrics and generating diagnostic figures.

## Workbench

### Executive Verdict & Smallest Defensible Implementation

Designed, implemented, and verified a deterministic (`seed = 42`) falsifiable tournament for **T10-B** (prioritized) and **T10-D** built around the versioned `round10.v1` handoff schema across both **8.640 µm** and **9.362 µm** native-voxel domains. All **23/23 pytest assertions passed in 11.90 s** on CPU with **0 B mutation** of frozen prediction stacks, zero hard vetoes, zero active skips, and strict CT-only registration invariance (`0.0` drift under random prediction perturbation). Real-CT / GPU measurements are explicitly left blank (`null`) because no real CT volumes are mounted in the sandbox.

- **Smallest defensible deployment package (`A6`, optional Commission 10B `C` features absent):**
  1. **`B1-2` Physical Bidirectional 3D Neighbor + Terminal-Ray Probe:** Recovers both overlooked `-1` contacts (`trk_009` at `-19.01 µm` / `-20.60 µm`) and nonconsecutive `+1` physical neighbors (`trk_042` at `+64.80 µm` / `+70.22 µm`), detects fold-backs and projection collisions, and distinguishes unindexed outer papyrus tissue (`unresolved_outer_interface`) from confirmed outer voids.
  2. **`B2-2` CT-Only Disjoint-Tile Bidirectional Registration:** Defeats the swapped-argument symmetric-NCC algebraic trap (where `B2-1` yields `2.13 × 10⁻¹¹ µm` inverse error on independent noise and `1.79 × 10⁻¹³ µm` on periodic fibers) by using spatially disjoint forward/reverse tiles, held-out CT patches, and peak-to-second-peak margin (`r1 − r2`). Passes identical `(0, 0)`, even `(+4, -6) px`, and odd `(-3, +5) px` shifts while rejecting noise (`cycle_err = 62.81 / 68.05 µm`, `heldout_zncc = 0.0849`), periodic fibers (`peak_margin = 4 × 10⁻⁶`), and mismatched landmarks.
  3. **`B3-2` Max-Contributor Weight Tracing + `B4-2` Non-Veto 5-Disposition Router:** Separates geometric proximity (`1.00`) and potential stencil union (`0.333` at `±3 vx`) from actual per-pixel max-contributor sharing (`0.004` on `30.2 µm` single-face contacts vs. `0.644` on touching contacts, abstaining when exclusive evidence vanishes), separates void-hugging clipped rims (`intact_continuation = 0.000` → `rim_adjacent_review`) from true truncated strokes (`intact_continuation = 0.824 / 0.882` → `supported_localization`), and eliminates `B4-1` hard-veto recall losses.
  4. **`D1-2` Anti-Transitive Clique Grouping + `D2-2` Matched-Budget Nominator:** Eliminates `A–B–C` transitive chaining and parallel-wrap/same-track suppression (`0` inappropriate mergers vs. `4`/`3` for `D1-0` and `2` for `D1-1`), bundles ambiguous contacts into honestly costed `110 s` dual-face views (`2/2` both faces visible within `960 s` budget vs. `0/2` for Legacy Top-1), lifts synthetic verified recall from `0.353` to `0.765` with `0.000` conditional baseline loss, `0.000` duplicate rate, `1.39 FP/cm²` (vs. `2.78`), `49.01 uniq/hr` (vs. `45.00`), and `0` items nominated in the empty noise band.

- **Critical Statistical & Budget Findings:**
  - **Honest dual-face cost vs. priority trap:** Pure linear `score / cost` ranking penalized `110 s` dual-face ambiguous contacts and `90 s` unresolved outer interfaces below weaker `60 s` single views, losing baseline detections; sublinear cost damping (`(cost_min)^0.15`) with equal risk weight (`1.00`) for `supported_localization`, `ambiguous_contact`, and `unresolved_outer_interface` eliminated all conditional baseline loss while still charging full honest review times against the fixed budget.
  - **2 pp non-inferiority power floor:** Even with `0` observed block losses, certifying a one-sided 95% exact Clopper-Pearson upper bound $\le 2.0\text{ pp}$ requires at least $N \ge \lceil \ln(0.05) / \ln(0.98) \rceil = 149$ independent verified blocks/events. On the 8-block synthetic tournament, overall paired loss is `-41.2 pp` (`boot UCB = -22.2 pp`, `t-UCB = -22.3 pp`), while the 4-block `truncated` and `small` subgroups show `0` losses (`boot UCB = 0.0 pp`) yet properly trigger `retain_frozen_baseline` under exact small-N power bounds until real-CT acceptance reaches sufficient sample size.

![Figure 1: Round 10A measured synthetic diagnostic synthesis across B3 overlap decomposition at 8.640 µm, B2-2 CT-only true-inverse registration pass/reject behavior, T10-D matched-budget (960 s) comparison, and paired block-level 95% recall-loss upper bounds versus the +2.0 pp non-inferiority margin.](Round%2010A%20Co-scientist/Return/round10a_operator_diagnostics.png)

### Key Measured Benchmarks & Tournament Comparison (`seed = 42`)

| Domain / Metric | Legacy Baseline (`D2-0` / `B*-0`) | Competing Runner-Up (`D2-1` / `B*-1`) | Recommended (`D2-2` / `B*-2`) | Provenance |
|---|---:|---:|---:|---|
| **B1 Overlooked `-1` / Nonconsec `+1` (`8.640 µm`)** | `None` / `trk_011` | `trk_009` / `trk_011` | **`trk_009` (`-19.01 µm`) / `trk_042` (`+64.80 µm`)** | Measured CPU Synthetic |
| **B2 Noise Cycle/Inv Err (`8.640` / `9.362 µm`)** | Leaks preds (`B2-0`) | `2.13e-11` / `2.30e-11 µm` (false PASS) | **`62.81` / `68.05 µm` (REJECT)** | Measured CPU Synthetic |
| **B3 Single-Face Contact Overlap (`±3 vx`, `30.2 µm`)** | `1.000` (proximity) | `0.333` (potential stencil) | **`0.004` (max-contrib sym)** | Measured CPU Synthetic |
| **B4 Truncated Stroke & Single-Face Fate** | Missed rim (`r~0.3`) | **Lost both (`hard_veto=True`)** | **Both kept (`supported_localization`)** | Measured CPU Synthetic |
| **D1 Inappropriate Mergers (`8.640` / `9.362 µm`)** | `4` / `3` (`D1-0`) | `2` / `2` (`D1-1` A–C & parallel) | **`0` / `0` (`D1-2`, 2 dual bundles)** | Measured CPU Synthetic |
| **D2 Recall / Dual-Face Vis. / Dup Rate (`960 s`)** | `0.353` / `0/2` / `0.000` | `0.706` / `2/2`* / `0.125` | **`0.765` / `2/2` / `0.000`** | Measured CPU Synthetic |
| **D2 False Reviews per `cm²` / Uniq Events per hr** | `2.78` / `45.00` | `2.78` / `45.00` | **`1.39` / `49.01`** | Measured CPU Synthetic |
| **CPU Streaming (`8` tiles `64×64×17`, `8.640` / `9.362`)** | — | — | `2.89 s` (`361 ms/tile`), `3.91 MB` heap, `192 MB` RSS, `3.68 MB/s` | Measured CPU Synthetic |
| **Working Set (`512×512×17` pair + `1024²` FFT)** | — | — | `230.0 MB` (`< 10 GB` envelope) | Analytical Projection |
| **Real-CT GPU / Disk `.zarr` Latency & Acceptance** | *(blank)* | *(blank)* | *(blank — real CT & GPU unavailable)* | Not Run |

:::details Top Reasons to Reject This Proposal (Stop-Gates for Real-CT Development & Acceptance)
1. **Paired recall-loss margin violation:** One-sided 95% paired block-level UCB on `Recall_baseline − Recall_BD` exceeds `+2.0 pp` overall, or any baseline truncated/small stroke is displaced by rim routing or capacity exhaustion.
2. **Underpowered acceptance split:** Fewer than `N = 149` independent verified blocks/events (at zero losses) are available to certify a `2.0 pp` exact non-inferiority bound → retain frozen baseline.
3. **3D receptive-field leakage exceeding sampling stencil:** Frozen 3D network context bleeds across contacting sheets beyond `±3 vx` even when `B3-2` shows `max_contributor_overlap = 0.0`, producing overconfident `supported_localization` calls.
4. **CT registration collapse on real fibers:** `B2-2` rejects `> 50%` of genuinely adjacent real-CT pairs due to periodic fiber ambiguity or genuinely `0.07–0.08` CT correlation, inflating dual-face `ambiguous_contact` burden past budget.
5. **Dual-face budget starvation:** Honest `110 s` dual-face and `90 s` outer-interface charges reduce unique verified events per hour below matched-budget `D2-1` Top-K alone or push ambiguous contacts into `excluded_by_capacity`.
6. **Outer-ray threshold miss on low-attenuation terminal sheets:** Fragile unindexed outer papyrus with CT `< 100` misclassified as `confirmed_outer_void`.
7. **Ultra-short truncated strokes (`< 28 µm`):** Genuine torn strokes shorter than `rim_band_um` routed to lower-priority `rim_adjacent_review` (`w = 0.45`) and dropped under tight budgets.
8. **Scan-domain drift (`8.640` vs. `9.362 µm`):** Fixed physical settings degrade on one scan pitch/energy domain when evaluated separately.
:::

### Deliverables in the Files Panel

- **Full Tournament Report (schema, all 18 mechanisms with equations/complexity/counterexamples, paired ablation design, governance protocol, rejection list):** @Round 10A Co-scientist/Return/Round_10A_Co_Scientist_Hypothesis_Tournament.md
- **Deterministic Python 3.12 NumPy/SciPy Reference Module (`round10.v1`, `B1–B4`, `D1–D2`, fixtures, streaming profiler):** @Round 10A Co-scientist/Return/turn10a_operators.py
- **Pytest Verification Suite (`23/23` PASSED in `11.90 s`):** @Round 10A Co-scientist/Return/test_round10a_operators.py
- **Measured Synthetic Benchmark & Streaming Telemetry JSON (`seed = 42`):** @Round 10A Co-scientist/Return/round10a_benchmark_results.json
- **Diagnostic Figures (`.png` / `.svg`):** @Round 10A Co-scientist/Return/round10a_operator_diagnostics.png and @Round 10A Co-scientist/Return/round10a_operator_diagnostics.svg
