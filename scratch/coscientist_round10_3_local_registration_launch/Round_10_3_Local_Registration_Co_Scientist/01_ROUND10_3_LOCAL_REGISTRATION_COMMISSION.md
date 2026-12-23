# Co-Scientist commission · When does patch alignment localize a smaller target?

Suggested scope for one methods tournament. The text below stands alone. Use synthetic inputs only. No private data, coordinates, code, images, credentials, model weights or repository access are required.

## Question

Design a CT-only test that decides whether a displacement estimated from a textured patch also describes a specified smaller target inside it. The output must allow three outcomes — locally supported, locally contradicted, and insufficient evidence. The test will be used before attributing a downstream signal to one of two closely spaced surfaces. A match in both directions can still be driven by surrounding texture. Distinct nearby layers may have no physically meaningful point correspondence. Distinguish this case from uncertain estimation of a real correspondence.

## Setting and observations

Inputs are two regularly indexed surface maps embedded in a common 3D volume, their valid masks, tangents, oriented normals, raw midplane intensities, interpolation weights, a frozen target mask and a patch displacement proposal. The grid can be anisotropic in physical space. Assume native pitches near 9 µm. Projecting a neighbor to the target grid involves bilinear surface sampling of trilinearly interpolated CT. Neighboring surface samples can reuse the same voxels. Expect folds, variable sampling density, partly missing support, repeated fibers, local compression and faint texture.

The available reference methods are masked zero-mean normalized cross-correlation on raw CT and on a mask-normalized difference of Gaussians with physical scales of 12 and 75 µm. Each uses a distinct-peak ambiguity check and an independent reverse proposal. A simple local check scores the target at the patch shift and compares it with an integer local optimum. A nominal tolerance of 25 µm is available for synthetic error scoring. This tolerance is a test setting. Its biological significance has not been established.

A small development exercise exposed three failure modes. An impressive whole-patch match can coexist with unrelated tissue inside a smaller target. A smooth known warp can defeat both forward and reverse checks. Near the tolerance, local integer peak estimates can let wrong matches through while rejecting good ones. Subpixel interpolation improves some of these cases. We need a way to recognize when the local data are too weak to decide.

## Tournament

Develop at least three substantially different approaches. Include a simple control, a local deformation model with explicit limits on overfitting, and a method that quantifies ambiguity or non-identifiability. Test the hypothesis that exclusion of common source voxels and a target-specific uncertainty estimate explain most apparent gains. Let the evidence determine which proposals survive. A conclusion that no method can decide on a specified class of inputs is useful if accompanied by a diagnostic or counterexample.

For each proposal provide the following.

1. State which physical quantity it estimates. Define the forward and reverse conventions, the tangent metric in µm, support requirements and handling of unavailable or conflicting evidence. Explain invariance to consistent reversal of parameter axes or stored normals. Separate orientation, near-singularity and clipped projections.
2. Specify how the patch fit excludes a held-out target and its complete source footprint. Include all positive bilinear and trilinear weights, filter support, possible search displacements, both directions and common voxels across sheets. Separate measurements used to choose or refine the transform from those used to judge it. For a target too small for disjoint evidence, give an explicit abstention rule.
3. Describe the statistical unit and the null hypothesis. Quantify risk under a search over multiple lag peaks, correlated texture, shared physical events, variable target shape and alternative prefilters. Include a sham or negative control that preserves the nuisance structure. An empirical calibration procedure with stated exchangeability assumptions is acceptable.
4. Give runnable NumPy/SciPy reference code or precise pseudocode, a deterministic toy generator, time and memory scaling, expected failure modes, unit tests and minimal per-side audit fields. Expose a score or interval, a decision and a reason. Do not use neural predictions, downstream ranking, ink labels or recognition of letters.

## Required challenges and evaluation

- Pair each mismatch with an otherwise identical correct match. Vary texture, noise, phase, displacement direction, target size and shape, and the boundary between target and surrounding tissue. Include correct small translations, subpixel shifts, small rotations, smooth elastic changes, an unrelated target inside a convincing flank, and a translated target disagreeing with its flank. Include displacements on both sides of the tolerance and strong repetitive or uninformative cases.
- Include surfaces with shared CT voxels, unequal sampling, oblique tangents, genuine folds, changes in orientation convention, gaps and interpolation outside valid support. Include decoys that pass reverse consistency.
- Check the generator using known physical landmarks and a forward–inverse round trip. If the generator samples B at y from A at y − d(y), solve y − d(y) = x to obtain the true forward location for each x. Separate unobservable landmarks and state the retained fraction.
- Compare unchanged patch-only, integer-local and subpixel-local baselines. Measure wrong accepted targets per attempted target and per accepted target, false acceptance on no-match cases, correct acceptance, unnecessary abstention, support coverage, median and upper-tail physical error. Match methods on coverage and report risk as coverage varies. Use a shared evaluation support for paired comparisons. Keep repeated pitches and perturbations of a source in one group. Reserve novel texture families, displacements and source groups for a single frozen test.
- Give a falsification criterion for each proposal and one smallest local experiment that would distinguish the top two. Distinguish computed outcomes from predictions. Return a short ranked recommendation, including the conditions under which every proposal should abstain.

## Limits

This is a methods study. No model training, real-data retrieval, remote compute allocation, release or challenge submission. Leave downstream weights and thresholds untouched. No promotion decision is delegated to this commission.
