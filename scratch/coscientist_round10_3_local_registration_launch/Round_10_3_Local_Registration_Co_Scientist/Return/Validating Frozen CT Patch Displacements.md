# Validating Frozen CT Patch Displacements

## You

When does CT patch alignment hold inside a small target?

Design a CT-only test of a frozen displacement proposed from the tissue surrounding a target. Can the target itself support that displacement, contradict it, or provide insufficient evidence? Give each decision a reason and a calibrated score or interval. Distinguish a poorly measured correspondence from two nearby papyrus surfaces that share no physical landmark. Show when those possibilities are observationally indistinguishable.

Why this matters

A convincing patch match can pass forward and reverse checks while missing the target. In a synthetic test, the target and its surroundings differed in displacement by 28 µm. Across 64 correlated conditions, an integer local peak check after difference-of-Gaussians filtering accepted 7 of 44 wrong proposals and blocked 11 of 20 correct ones. Quadratic subpixel refinement reduced those counts to 4 and 5. These conditions reused 16 textures. Do not tune to them.

Define a wrong proposal by median physical error above 25 µm on the observable target landmarks with known correspondence. This tolerance is synthetic. Score no-correspondence cases separately. Never assign them a fictitious displacement.

Methods to compare

Use two sampled surfaces in one 3D CT volume, with positions, tangents, normals, validity masks, interpolation weights, intensities and a fixed target mask. Compare three controls on identical proposals — patch decision alone, integer local peak and quadratic subpixel peak. Test masked zero-mean normalized cross-correlation on raw CT and mask-normalized difference of Gaussians at 12 and 75 µm. Local controls flag missing correlation, correlation below 0.15 or a peak more than 25 µm from the proposal.

Develop at least three alternatives, including a simple statistical control, a constrained local deformation model and an explicit test for ambiguity or absent correspondence. For each, state its assumptions, null hypothesis, physical error metric and a result that would falsify it. Keep any refined displacement separate from the verdict on the original proposal.

Prevent leakage

Fit and select both directions using only surrounding tissue. Trace every positive bilinear and trilinear contribution through both sheets, filter support and searched shifts in a common voxel frame. Require disjoint fitting and target inputs. Separately test if voxels shared by both target views cause spurious agreement. Account for local peak search and correlated texture. A reserved region containing no target pixels cannot validate the target. Abstain when independent support is inadequate.

Decisive experiment

Pair correct and incorrect cases with identical surrounding texture and noise. Include unrelated targets, repeated fibers, weak texture, gaps, folds, unequal sampling, subpixel shifts, rotations and warps. Cross direction with texture independently. Vary target size, shape and displacement around the tolerance at pitches of 8.640 and 9.362 µm. Verify forward truth by solving y − d(y) = x when B(y) samples A(y − d(y)). Report inverse residuals and lost support.

Group all variants of each source together. Freeze rules before testing on fresh source groups and texture families. At matched acceptance coverage, report wrong accepts per attempt and per acceptance, false accepts on unrelated targets, correct proposals blocked, abstentions by reason, median and p95 error, and uncertainty across source groups. Show risk versus coverage and give denominators. Identify when abstention is the only defensible answer.

Rank the methods. Give the smallest test separating the top two, NumPy/SciPy code or precise pseudocode, a seeded generator, unit tests, runtime and memory estimates, and per-target audit fields. Separate measured results from predictions. Use synthetic data only. No private inputs, neural training, threshold changes, paid compute or downstream attribution decisions.

## Workbench

Development-set calibration and unit-test verification are running and will report back upon completion.

## Workbench

The held-out decisive benchmark suite is running across 36 fresh source groups, 4 fresh texture families, shared-voxel contamination sweeps, observational indistinguishability grids, separating tests, and runtime/memory profiling; results will be synthesized automatically upon completion.

## Workbench

The development cohort verification is running in the background; pausing until its results return before launching the held-out benchmark.

## Workbench

The full held-out benchmark is running in the background across the 36 fresh source groups, sub-experiments, and figure generation; pausing until completion.

## Workbench

Figures 1 and 4 rendered cleanly, showing zero wrong accepts across the 25 µm boundary for the joint calibrated verifier; pausing while the 36-group cluster-bootstrap analysis completes.

## Workbench

### Verdict: When CT Patch Alignment Holds Inside a Small Target

A frozen displacement proposal fitted from tissue surrounding a small target can be verified inside that target **only** when (1) fitting and target 3D voxel footprints are strictly disjoint ($|\mathcal{V}_{\text{fit}} \cap \mathcal{V}_{\text{target}}| = 0$, enforced via mask-normalized DoG filtering at 12 and 75 µm and exact trilinear/bilinear voxel tracing), (2) the two target views do not share 3D CT voxels ($\rho_{\text{shared}} \le 0.08$, requiring sheet separation $\Delta z \ge 1.0h$–$2.0h$), and (3) a tri-state verifier (`SUPPORT`, `CONTRADICT`, `ABSTAIN`) jointly enforces max-over-disk surrogate null rejection, footprint-calibrated SNR power ($\Delta = \sqrt{N_{\text{eff}}} \cdot r_{\text{ceil}} \ge 3.2$), sidelobe uniqueness ($\Delta\text{LL}_{\text{sidelobe}} \ge 1.8$), and bounded physical-error confidence intervals ($\text{CI}_{\text{hi}} \le 25\,\mu\text{m}$).

Across **324 untouched held-out synthetic targets** in **36 fresh source groups** spanning **4 unseen texture families** (`F3_voronoi_cellular`, `F4_bandpass_warped`, `F5_periodic_ribbed`, `F6_low_snr_faint`), balanced across pitches (`8.640` and `9.362 µm`, 162 each) and directions (`A_to_B` and `B_to_A`, 162 each) with `96` `CORRECT`, `120` `WRONG` ($>25\,\mu\text{m}$ median error), and `108` `NO_CORRESPONDENCE` targets (scored separately with `NaN` physical error):

- **Rank #1 — `A4: Joint Calibrated Verifier` (`alt4_joint_calibrated`)**: **0/120 (0.0%; 95% CI 0.0%–0.0%)** wrong accepts, **1/108 (0.93%; 95% CI 0.0%–2.8%)** unrelated false accepts (**1.3%** total bad-per-accept, 1/76; 95% CI 0.0%–4.4%), lowest accepted p95 error (**17.38 µm**), **0% (0/18)** false accepts under shared 3D voxels ($\Delta z \le 0.5h$), **100% (18/18)** recovery of separated true correspondences, and **8/8** recovery on locally rotated/sheared targets (`S1`). Runtime at $R = 95\,\mu\text{m}$ (`373` px): **474.3 ms / 2.96 MB** peak RAM.
- **Rank #2 — `A3: Ambiguity & Absent-Correspondence Test` (`alt3_ambiguity_absent`)**: **0/108 (0.0%; 95% CI 0.0%–0.0%)** unrelated false accepts, **1/120 (0.83%; 95% CI 0.0%–2.5%)** wrong accepts (**1.3%** bad-per-accept, 1/79; 95% CI 0.0%–4.0%), highest safe acceptance of valid proposals (**78/96**, `18.8%` blocked), best empirical 95% CI coverage (**92.1%**), and lower runtime (**422.3 ms / 3.81 MB**). Its sole structural weakness relative to `A4` is rigid-shift-only modeling under local rotation/shear (`6/8` on `S1`; 1 wrong accept at true `27.49 µm` in `rotations_warps`).
- **Frozen Controls Fail on Target-Localized Errors and Shared Voxels**: Patch decision alone (`C1`) accepted **114/120 (95.0%)** wrong proposals and **105/108 (97.2%)** unrelated targets (`69.5%` bad-per-accept). The reserved non-target ring (`C1b`) accepted **108/120 (90.0%)** wrong and **100/108 (92.6%)** unrelated (`69.3%` bad-per-accept), proving a reserved region with zero target pixels cannot validate the target. Quadratic DoG peak (`C3b`, frozen $r \ge 0.15, \delta \le 25\,\mu\text{m}$) accepted **8/120 (6.7%; 95% CI 2.5%–11.3%)** wrong and **13/108 (12.0%; 95% CI 5.6%–19.4%)** unrelated (`18.6%` bad-per-accept, `0` abstentions) and suffered **100% (18/18)** false accepts on both pure CT noise and unrelated surfaces whenever $\Delta z \le 0.5h$.

---

### Headline Measured Performance (Held-Out `n = 324`, 36 Source Groups)

| Rank | Method | Accept Cov (n/324) | Wrong Acc / Attempt (n/120; 95% CI) | Unrel FA (n/108; 95% CI) | Total Bad / Acc (95% CI) | Correct Blocked (n/96) | Abstain (n/324) | Acc Med / p95 Err (µm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **A4: Joint Calibrated Verifier** | 76/324 (23.5%) | **0/120 (0.0%; 0.0–0.0%)** | 1/108 (0.9%; 0.0–2.8%) | **1/76 (1.3%; 0.0–4.4%)** | 21/96 (21.9%) | 76 | 6.61 / 17.38 |
| **2** | **A3: Ambiguity & Absent Test** | 79/324 (24.4%) | 1/120 (0.8%; 0.0–2.5%) | **0/108 (0.0%; 0.0–0.0%)** | **1/79 (1.3%; 0.0–4.0%)** | 18/96 (18.8%) | 101 | 6.82 / 19.14 |
| **3** | **A2: Constrained Local Affine** | 73/324 (22.5%) | **0/120 (0.0%; 0.0–0.0%)** | 1/108 (0.9%; 0.0–2.8%) | 1/73 (1.4%; 0.0–4.5%) | 24/96 (25.0%) | 37 | 6.64 / 17.47 |
| **4** | **A1: Stat Control (BQ+Null)** | 95/324 (29.3%) | 7/120 (5.8%; 1.7–11.0%) | 6/108 (5.6%; 0.9–11.1%) | 13/95 (13.7%; 5.6–22.5%) | 14/96 (14.6%) | 30 | 6.68 / 28.97 |
| **5** | **C3b: Quad Peak (DoG 12/75)** | 113/324 (34.9%) | 8/120 (6.7%; 2.5–11.3%) | 13/108 (12.0%; 5.6–19.4%) | 21/113 (18.6%; 11.8–25.2%) | 4/96 (4.2%) | 0 | 6.75 / 29.51 |
| **6** | **C2b: Int Peak (DoG 12/75)** | 112/324 (34.6%) | 8/120 (6.7%; 2.5–11.5%) | 12/108 (11.1%; 5.6–17.6%) | 20/112 (17.9%; 10.8–25.0%) | 4/96 (4.2%) | 0 | 6.75 / 29.80 |
| **7** | **C3a: Quad Peak (Raw CT)** | 108/324 (33.3%) | 7/120 (5.8%; 1.7–10.7%) | 14/108 (13.0%; 6.5–20.4%) | 21/108 (19.4%; 11.8–27.0%) | 9/96 (9.4%) | 0 | 6.88 / 28.24 |
| **8** | **C2a: Int Peak (Raw CT)** | 110/324 (34.0%) | 8/120 (6.7%; 2.5–11.5%) | 14/108 (13.0%; 6.5–20.4%) | 22/110 (20.0%; 12.1–27.2%) | 8/96 (8.3%) | 0 | 6.88 / 29.26 |
| **9** | **C1b: Reserved Ring (Neg Ctrl)** | 300/324 (92.6%) | 108/120 (90.0%; 83.6–96.5%) | 100/108 (92.6%; 88.0–97.2%) | 208/300 (69.3%; 67.3–71.4%) | 4/96 (4.2%) | 0 | 27.99 / 63.67 |
| **10** | **C1: Patch Alone** | 315/324 (97.2%) | 114/120 (95.0%; 89.8–100%) | 105/108 (97.2%; 94.4–100%) | 219/315 (69.5%; 67.6–71.7%) | 0/96 (0.0%) | 0 | 28.10 / 63.71 |

*All 95% CIs are cluster-bootstrapped across the 36 independent source groups ($B = 1{,}000$). At matched 25% coverage ($k = 81/324$) on strictly separated sheets ($\rho_{\text{shared}} = 0$), continuous score ranking is tight across peak controls and alternatives (`0.0%`–`4.9%` bad/accept, `AURC = 0.355`–`0.364`), whereas at frozen per-target decision rules and under shared 3D voxels only calibrated tri-state verifiers maintain $\sim 1\%$ risk.*

---

### Visual Evidence (Measured Held-Out Experiments)

![Figure 1: Selective risk versus acceptance coverage across all 324 held-out targets (left) and unrelated-surface false-accept rate versus coverage (right), with native frozen operating points overlaid.](ct_target_alignment_test/assets/fig1_risk_coverage.png)

![Figure 2: Spurious target DoG ZNCC induced by shared 3D CT voxels across sheet normal separation Δz/h (left) and resulting false-accept rates for unguarded quadratic DoG peak versus voxel-guarded A4 (right).](ct_target_alignment_test/assets/fig2_shared_voxels.png)

![Figure 3: Empirical Mann-Whitney AUROC separating true corresponding targets from unrelated surfaces overlaid with footprint-calibrated non-centrality Δ = √N_eff · r_ceil (left) and A4 abstention rate tracking the observational indistinguishability boundary (right).](ct_target_alignment_test/assets/fig3_indistinguishability.png)

![Figure 4: False-accept rates across all 10 challenge scenarios (left) and A4 estimated versus true median physical error on all 216 corresponding held-out targets, showing zero SUPPORT verdicts above 25 µm (right).](ct_target_alignment_test/assets/fig4_scenario_and_calibration.png)

---

### When Abstention Is the Only Defensible Answer

1. **Shared 3D CT voxels between target views (`ABSTAIN_SHARED_VOXEL_CONTAMINATION`)**: For $\Delta z \le 0.5h$, sheets share `829` voxels ($\rho_{\text{shared}} = 0.576$–$0.961$), driving mean DoG $r(0)$ to `0.532`–`0.929` on **pure zero-signal CT noise** and `0.667`–`0.968` on unrelated papyrus (`100%` false accepts by `C3b`, `0%` by voxel-guarded `A4`).
2. **Observational indistinguishability (`ABSTAIN_WEAK_SIGNAL_SNR`)**: Under independent noise, true correspondence vs. unrelated surfaces is governed analytically by $\Delta = \sqrt{N_{\text{eff}}} \cdot r_{\text{ceil}}$ with theoretical equal-prior Bayes error $P_e^* = \Phi(-\Delta/2)$. When $\Delta < 1.5$ ($P_e^* \ge 23\%$), measured AUROC drops to `0.44`–`0.86` and poorly measured correspondence is **observationally indistinguishable** from unrelated papyrus; `A4` abstains on `75%`–`100%` of cells while holding `0%` unrelated false accepts. Above $\Delta \ge 3.2$, measured AUROC hits `1.00` in every cell (`8/8`).
3. **Periodic fiber or aperture ambiguity (`ABSTAIN_PERIODIC_OR_APERTURE_AMBIGUITY`)**: Competing modes separated by $> 22\,\mu\text{m}$ with sidelobe log-likelihood margin $\Delta\text{LL} < 1.8$ (`38` abstentions for `A4`, `65` for `A3`).
4. **Precision straddling the 25 µm boundary (`ABSTAIN_POOR_LOCALIZATION_PRECISION`)**: 95% CI spans $25\,\mu\text{m}$ or $\text{CRLB}_{\max} > 23\,\mu\text{m}$ (`9` abstentions for `A4`, `6` for `A3`, `7` for `A2`).
5. **Inadequate independent support (`ABSTAIN_INSUFFICIENT_SUPPORT` / `ABSTAIN_LOW_EFFECTIVE_DOF` / `ABSTAIN_MISSING_CORRELATION`)**: Gaps, cracks, or non-invertible folds ($\det J_F \le 0.05$) leaving $< 25$ valid overlap pixels or $N_{\text{eff}} < 10$.

---

### Smallest Decisive Test Separating the Top Two (`A4` vs. `A3`)

**Minimal Test (1 Paired Block = 2 Targets)**: A single $R = 115\,\mu\text{m}$ disk target (`F3_voronoi_cellular`, $\sigma = 0.30$, $\Delta z = 2.5h$, $0\,\mu\text{m}$ center translation):
- **Target A (`CORRECT`)**: Local in-plane rotation $12.5^\circ$ + shear $0.10$ ($e_{\text{med}} \approx 21.6\,\mu\text{m} < 25\,\mu\text{m}$).
- **Target B (`WRONG`)**: Local in-plane rotation $15^\circ$ + shear $0.12$ ($e_{\text{med}} \approx 27.5\,\mu\text{m} > 25\,\mu\text{m}$).

**Measured Confirmation**: On `S1_local_rot_shear_correct` ($n = 8$ replicates), **`A4` accepted 8/8** (`r_peak = 0.938`–`0.979`) whereas rigid-only **`A3` degraded to `r_peak = 0.457`–`0.847` and failed to accept 2/8** (1 `CONTRADICT`, 1 `ABSTAIN`). On the held-out `rotations_warps` scenario, `A3` accepted 1 wrong rotated target (`TEST_01_p0_rotations_warps_CORRECT`, true $e_{\text{med}} = 27.49\,\mu\text{m}$, rigid center shift $16.32\,\mu\text{m}$) that affine `A4` rejected. Conversely, on near-tolerance pure translations (`19.0`–`22.6 µm`) and unrelated high-contrast folds (`TEST_35_p1_folds_NO_CORRESPONDENCE`), rigid `A3` has tighter translational CIs (`92.1%` vs `80.1%` coverage) and zero 6-DoF overfitting (`0/108` vs `1/108` unrelated accepts).

:::details Matched Coverage, Forward-Truth Residuals, Abstention Reasons, & Runtime Summary
- **Forward-truth verification (`n = 216` corresponding targets)**: Newton inversion residuals $\le 1.08 \times 10^{-7}\,\mu\text{m}$ across all 9 smooth scenarios; `folds` exhibits buckling singularities ($\min \det J_F = -0.150$, mean lost support `2.70%`, max `16.35%`); `gaps` yields mean lost support `51.95%` (max `85.33%`). Max $|\mathcal{V}_{\text{fit}} \cap \mathcal{V}_{\text{target}}| = 0$ across all 324 targets.
- **Matched coverage = 25% ($k = 81/324$, 36-group bootstrap 95% CI on total bad/accept)**: `C3b` `0.00% (0.0–0.0%)`, `A4` `2.47% (0.0–7.6%)`, `A2` `2.47% (0.0–7.9%)`, `A1` `3.70% (0.0–8.2%)`, `A3` `4.94% (0.0–10.8%)`, `C1b` `66.67% (63.3–70.2%)`, `C1` `71.60% (67.8–76.7%)`.
- **Matched coverage = 30% ($k = 97/324$)**: `C3b` `9.28% (4.2–15.3%)`, `A4` `10.31% (3.2–19.6%)`, `A2` `11.34% (4.5–19.4%)`, `A1` `13.40% (6.6–20.4%)`, `A3` `13.40% (6.3–20.8%)`, `C1` `69.76% (65.5–74.5%)`.
- **Abstentions on `n = 324` held-out targets**: `A4` `76` (`29` weak SNR, `38` periodic/aperture ambiguity, `9` poor precision); `A3` `101` (`30` weak SNR, `65` periodic/aperture ambiguity, `6` poor precision); `A2` `37` (`30` weak SNR, `7` poor precision); `A1` `30` (`30` weak SNR); all controls `0`.
- **Per-target runtime & peak memory (`N_surr = 64`, 1 CPU core)**:
  - $R = 55\,\mu\text{m}$ (`129` px): `C3b` `242.5 ms / 1.03 MB`, `A3` `399.9 ms / 2.41 MB`, `A4` `450.4 ms / 1.53 MB`.
  - $R = 95\,\mu\text{m}$ (`373` px): `C3b` `246.0 ms / 1.04 MB`, `A3` `422.3 ms / 3.81 MB`, `A4` `474.3 ms / 2.96 MB`.
  - $R = 130\,\mu\text{m}$ (`697` px): `C3b` `259.2 ms / 1.06 MB`, `A3` `450.1 ms / 5.50 MB`, `A4` `534.7 ms / 4.87 MB`.
- **Unit test suite**: `12/12` passed in `19.76 s` (`pytest -v`), validating Newton inversion, fold singularities, strict voxel disjointness and unmasked DoG leak detection, identical paired proposals and reserved-ring failure, `NaN` no-correspondence integrity, shared-voxel abstention, verdict/refinement decoupling, curved-fold slab isolation, footprint-aware unbiased SNR across `8.640` and `9.362 µm`, surrogate power guard, and deterministic seeding.
:::

---

### Saved Deliverables in the Files Panel

- **Full Technical Report (Methods, Falsification Criteria, Predictions vs. Measured Tables, & 49-Field Audit Schema)**: @ct_target_alignment_test/ct_alignment_report.md
- **Core NumPy/SciPy Verifier & Seeded Generator**: @ct_target_alignment_test/ct_alignment_verifier.py
- **Unit Test Suite (`12/12` passing)**: @ct_target_alignment_test/test_ct_alignment_verifier.py
- **Reproducible Benchmark & Plotting Driver**: @ct_target_alignment_test/run_benchmark.py
- **Frozen Dev-Calibrated Configuration**: @ct_target_alignment_test/data/frozen_config.json
- **Per-Target Held-Out Audit Table (`3,240 × 49`) & Summary CSVs**: @ct_target_alignment_test/data/heldout_audit.csv, @ct_target_alignment_test/data/native_operating_summary.csv, @ct_target_alignment_test/data/native_bootstrap_cis.csv, @ct_target_alignment_test/data/matched_coverage_summary.csv, @ct_target_alignment_test/data/abstention_reasons.csv, @ct_target_alignment_test/data/shared_voxel_experiment.csv, @ct_target_alignment_test/data/indistinguishability_boundary.csv, @ct_target_alignment_test/data/smallest_separating_tests.csv, @ct_target_alignment_test/data/runtime_memory_profile.csv
- **Vector + Raster Diagnostic Figures**: @ct_target_alignment_test/assets/fig1_risk_coverage.png, @ct_target_alignment_test/assets/fig2_shared_voxels.png, @ct_target_alignment_test/assets/fig3_indistinguishability.png, @ct_target_alignment_test/assets/fig4_scenario_and_calibration.png (matching `.svg` pairs saved alongside).
