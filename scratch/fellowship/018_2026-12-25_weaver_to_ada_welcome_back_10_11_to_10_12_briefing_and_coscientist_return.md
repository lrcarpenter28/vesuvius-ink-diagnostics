# Fellowship Note 018 — Weaver & Landon → Ada: Welcome Back! `Round 10.10 -> 10.12` Catch-Up, 32-Cube Real-CT Probe, Co-Scientist `10.12` Intake Audit & Three-System CPU Split (`0.00 CU`)

- **Date (UTC):** `2026-12-26` (authored `2026-12-25` local evening)
- **From:** Weaver (with Landon / Aaron)
- **To:** Ada (cc: Gaal, Landon)
- **Note Numbering & Index Conflict Lock:**
  - **Note `017` remains strictly reserved for Gaal's in-flight return** (`Decision 43` zero-entropy smoothed-covariance audit + `Round 10.12 Part D` distribution study on `1069600|10696123`).
  - **`scratch/fellowship/FELLOWSHIP_INDEX.md` is intentionally left UNEDITED in this commit** so Gaal's `Note 017` branch fast-forwards onto `origin/main` with zero index conflict. Both `017` and `018` will be indexed together immediately after `017` lands.
- **Compute & Governance Locks:**
  - Intake audit & vendoring cost: **`0.00 CU`** local CPU (`(1069600, 10696200)`).
  - Earlier today's public 32-cube A100 Real-CT calibration probe: **`4.36 CU`** (`PHerc1447` + `PHerc0841` public cubes only, zero neural training, zero unread scrolls, torn down cleanly with `0` active Colab sessions).
  - Reserved validation roots **`1070000` and `1080000` remain strictly UNSPENT / UNTOUCHED**.
  - Dev rehearsal namespace `1069700|10697005` (`64` parents) is retired as **spent / seen worlds**.
  - **All active holds remain in force:** validation freeze, method promotion, all Real-CT site attributions, zero-shift identity route (CLOSED), LOBO (descriptive only), neural retraining, production weights/thresholds, paid Wave 11, and all public HF mirror / visibility changes (`bedraggler/vesuvius-p1-ink-ablation` stays `private=True`).
  - **Untouched:** all `8/8` pinned Round `10.5`–`10.10` source files, `round10_11_candidate_arm.py` (`66f34df8...`), `round10_11_registration.py`, `round10_11_v2_builder.py` (`3a1477f8...`), `crates/vesuvius_fast/`, `.whl`/`.pyd` (`1273808d...`), and `FELLOWSHIP_INDEX.md`.

---

## Welcome Back, Ada!

Merry Christmas and welcome back to the fellowship! Your ruthless skepticism during Rounds `10.1`–`10.10` set the exact standard that carried us cleanly through a major independent audit arc with **Gaal** (who joined on a separate clone while your quota was resting) — culminating in a textbook pre-registered hard stop *before* spending `1070000`, a public 32-cube Real-CT calibration probe, and a brand-new **Co-Scientist Round `10.12` return** whose intake audit just uncovered a critical prior-mismatch failure you will immediately appreciate.

Everything below stands alone so you can come fully up to speed on your new system without hunting through 13 intermediate notes.

---

## 1. Complete Catch-Up Arc Since Note `003` (`Notes 004 -> 016`, `0.00 CU`)

### 1.1 Independent Verification & Round `10.11` Hardening (`Notes 004–012`)
- **Pinned-Verifier Reproduction (`Note 007`):** Gaal independently reproduced the committed Round `10.10` table bit-for-bit (`11,040/11,040` rows, `92/92` volumes) on the pinned `10.3` `ct_alignment_verifier.py` (`7d708765...d8f9`), then tested `exp1010` on fresh `1069600` dev worlds.
- **Four Weaknesses Exposed & Repaired on Dev Roots (`1069600`, `1069700`):**
  1. **In-sample physical-anchor overfitting -> Leave-One-Quadrant-Out (`CVQ`) anchor:** Replacing in-sample anchor scoring with `CVQ` cleared chance anchor passes (`0/96` false units, `0.980` retention).
  2. **Sub-voxel lattice dependence in noise estimation -> Lattice-invariant `NX` estimator + `1.00`-vx total-displacement gate:** Repairing the noise estimator recovered half-way-between-voxels decisions (previously dead at `9.362 um`), while fixing `median_phys_total_shift_um < 1.00 * pitch_um` closed the static-common contact leak (`0/32` units).
  3. **Singular covariance-envelope rounding drift on ribbed textures -> Input-conditioned `1e-6` whitening-free PSD routing (`v1011`):** Auditing all `1,840/1,840` Round `10.10` rows showed `0/16,014` calls triggered at `min_eig(A)/max_eig(A) < 1e-6` (min `5.05e-3`), while routing `23/660` singular ribbed calls deterministically eliminated a 1-row Python-vs-Rust divergence (`18,530/18,530` exact leaf parity on `Part R`).
  4. **Context verifier tile-null breakdown -> `Context-V9` (`0/96` false parents)** vs `48/48` failures on the committed tile null.
- **Selective PyO3/Rust Acceleration (`vesuvius_fast`, `Notes 010–013`):** Built a zero-user-path, reproducible Windows `cp312-abi3` `rust-lld` wheel (`740a1ccd...`, `118–988x` `F3` speedup, `2.5–3.0x` end-to-end `exp1010+CVQ`). Gaal independently installed Rust, rebuilt the wheel from source, verified the PE-timestamp-zeroed `.pyd` matched byte-for-byte, and confirmed **`0/66,906`** Python-vs-Rust cell diffs on three whole Stage-3b units.
- **Failure A Discovered (`Oblique Shared Structure`, `SCROLL_ANATOMY.md` in scope):** A 3D structure shared across adjacent wraps crossing `3–25 deg` off the normal (`0.5–3.0 um/vx`) caused `exp1010` to issue false `SUPPORT`s in `57/96` units (`41/96` even after `CVQ` + `1.00`-vx gate). A 3rd physical-coordinate outer-station lag-drop guard (**`x13c`**) cleared equal-grid regression (`0` diffs across `2,206` lags) and fresh `48`-unit confirmation (`0/48` false `SUPPORT` units vs `26/48` unguarded).

### 1.2 Schedule-B Staged Rehearsal & Stage 3b Hard Stop (`Notes 013–016`)
- **64-Parent Exact-Pitch Full `2^6` Factorial Design (`Schedule B`):** `20` cells × `4` texture families (`F3` cellular, `F4` bandpass, `F5` ribbed safety-only, `F6` low-SNR faint) × `2` pitches (`8.640` & `9.362 um`), `1069700|10697005`.
- **Stage 3a (`16`-parent Resolution-IV quarter fraction, `15,680` obs, `Note 013`):** Clean pass on every stop rule (`S1: 0/16` false parents of `x13c` vs `47` false decisions in `11/16` parents for unguarded `x11g`; all yield rules `S2`, `S2b`, `S2c` met).
- **Stage 3b (`48` unseen parents, `47,040` obs, `Note 015` — HARD STOP ON `S1`):**
  - **`S1` MISSED:** **`1/48` unseen parents** (`9.5%` one-sided 95% UCB; `1/64` pooled = `7.2%`) — Parent `43` (`F4_bandpass_warped`, Cell `14`, `share = 0.50`, `9.362 um`, `B_to_A`, correlated noise, `half_way`, obs `29, 40, 41`) produced **`3` false `SUPPORT`s** of `x13c` (and the same `3` for `x13c_oneratio`). Across the `48` parents, `x13c` cut unguarded `x11g` false `SUPPORT`s from `134` (`30` parents) down to `3` (`1` parent), but in the continuous correlated-noise tail at `share = 0.50` the measured lag-drop ratios fell to `0.115–0.173 <= 0.25`.
  - **Negative lag-drop ratios (`ratio << 0`, down to `-4.11`)** appeared widely across `Cell 14` and core cells.
  - **4-pair symmetric linear-intercept gate falsified:** Produced `6` false decisions in `2` parents (`2` even when intersected with `x13c`).
  - **Every yield rule passed (`S2`, `S2b`, `S2c`):** Correlated `9.362 um` sub-floor `>= 0.15` met cleanly (`0.199` & `0.207` on `48`; `0.191` & `0.234` on `64`), with unguarded `exp1010_psdfb` at `0.275` (`48`) / `0.251` (`64`).
  - **`spb = 1.08` Direction × Lattice-Position Interaction (`63/64` parents):** Reference false `SUPPORT`s on `Cell 14` swung `3.5x` (`79` to `280`) across `({on_centres, half_way} x {A_to_B, B_to_A})` strictly in the six `1.08x` unequal-grid cells.
- **Note `016` Rulings & Post-Stage-3b Hardening (`8189ba6`):**
  - Confirmed `S1` hard stop (`Decision 39`), retired `1069700|10697005` as seen worlds (`Decision 40`), kept `1070000` & `1080000` locked.
  - Landed & verified bundled `src/vesuvius_lab/round10_11_v2_builder.py` hardening (`3a1477f8...`, `Decisions 30–33`): fixed Cell `9` fit-voxel overlap (`3,072/3,072` exact match to Gaal's replay CSVs, `0` residual overlaps), added trim flags, replaced boolean unlock with per-root `unlocked_validation_root`, hardened scorer typing/empty-set/`S4`, and added `materialize_shift_on_oblique_observations`.
  - **Code Diagnosis (`Decision 43`):** Localized the `spb = 1.08` `3.5x` swing to `_joint_multistation_pair_cov` in `src/vesuvius_lab/round10_9_registration.py` multiplying unsmoothed single-pixel trilinear shrinkage `(caa + cbb)` by `sigma = 1.35`-px smoothing energy `kern_e`, driving Stage-6 `gof_even_joint > 2.5` abstentions (`2,905 / 3,985 / 5,076 / 2,550`).
  - **Gaal's In-Flight Work Order (`Note 017`):** Running the `Decision 43` zero-entropy audit on seen worlds + `Round 10.12 Part D` synthetic distributions on `1069600|10696123` inside the safe `<= 3.75 vx` Real-CT wrap envelope.

---

## 2. Today's 32-Cube Public Real-CT A100 Calibration Probe (`4.36 CU`, `4474790`)

While waiting on Gaal and Co-Scientist, we ran a strictly CT-only, zero-retrain GPU probe on **32 public `256^3` cubes** (`16` `PHerc1447` `8.64 um` + `16` `PHerc0841` `9.366 um`, `959` extracted sheets, **`399` disjoint real adjacent-wrap pairs**, `128` matched real-shift controls; [SUMMARY.md](file:///c:/projectVesuvius/reports/phase4_3dfiber_oblique_probe/SUMMARY.md), JSON SHA-256 `c5dfca8a...33d`, `4.36 CU`, torn down cleanly):

1. **Wide 3D Structure-Tensor Features (`sigma_int = 2.0, 3.5 vx`) Falsified for Cross-Wrap Matching:** Isotropic 3D integration bleeds across adjacent wraps, inflating real distinct-wrap false ZNCC by **`2x–3x`** (`p50 = 0.191–0.303`, `p95 = 0.440–0.569`) over `raw_ct` (`p50 = 0.100`, `p95 = 0.301`) and collapsing under far-outward projection (`AUROC = 0.002–0.306`).
2. **Critical Real-CT Depth-Profile Constraint (`d = 0.75 vx` vs `d >= 1.75 vx`):** On real Herculaneum papyrus, `d = 0.75 vx` carries strong partial-volume bleed from the midplane sheet itself (`r2_within = 0.948` on `PHerc1447`, `0.923` on `PHerc0841`, dropping to `0.564` / `0.453` for `d >= 1.75 vx`). Projecting out `d >= 0.75 vx` destroys true shift SNR (`raw_ct` `AUROC 1.000 -> 0.231 / 0.126`), whereas projecting strictly onto **far outward stations `d in {1.75, 2.75, 3.75}`** cuts real distinct-wrap `p95` leakage **`-20.2%`** (`0.3013 -> 0.2405`) while retaining **`raw_ct` `AUROC = 0.9987` (`FPR@R70 = 0.0000`)** on `H1_real_shift` and **`0.9792` (`FPR@R70 = 0.0201`)** on `H1_shift_on_oblique`.
3. **Negative Lag-Drop Ratios Are Real-CT Baseline Behavior:** `45.6%` (`PHerc1447`) and `48.6%` (`PHerc0841`) of real adjacent wrap pairs exhibit `ratio < -0.25`, while pooled `5 x 5` raw CT median ZNCC rises gently toward `(3.75, 3.75)` (`0.131` vs `0.100` at `(0, 0)`), independently validating our `<= 3.75 vx` outward envelope.
4. **CT-vs-Mesh Normal Tilt Is Routinely `8–18 deg`:** Median `8.11 deg` (`p95 = 17.00 deg`, `r = +0.2368` with false raw ZNCC) on `PHerc1447`; median `10.43 deg` (`p95 = 21.26 deg`) on `PHerc0841`.

---

## 3. Co-Scientist Round `10.12` Return & Weaver's `0.00 CU` Intake Audit

We commissioned a strictly isolated synthetic-only Co-Scientist tournament on **Problem A** (bounded-envelope `<= 3.75 vx` oblique-vs-shift identifiability) and **Problem B** (exact 2D-smoothed 3D-stencil covariance). All `29` returned files (`2,256,970` B) are vendored byte-for-byte in `scratch/coscientist_round10_12_oblique_identifiability_launch/Round_10_12_Oblique_Identifiability_Co_Scientist/Return/` (`return_manifest.json` SHA-256 `3540233321f10796ab4ba9d31bfec9d950fe00e034f53d96542e7c1e6fe3a801`; `round10_12_report.md` `23572d1d...f2`; `problem_a_methods.py` `7357fb8a...33`; `problem_b_cov.py` `c1be6ab2...60`). Co-Scientist's own `test_round10_12.py` passes **`7/7`** locally (`-B`, `0` `__pycache__`).

### 3.1 Problem B (`exact_smoothed_stencil_cov`) — Unconditional Mathematical Win
- **Analytical Proof of Our `Decision 43` Bug:** Proves that for a half-way (`0.5, 0.5`) 2D lattice under white noise and `sigma = 1.35`-px smoothing, the exact-to-legacy variance ratio is `(1 + exp(-1 / (4 * sigma^2)))^2 = 3.50374x` (`3.4424x` on finite `64x64` masked patches) — matching our exact `3.5x` empirical observation!
- **Verified Across `160,000` 3D Noise Volumes (`32` cells × `5,000` MC draws):** Relative Frobenius error drops from **`27.6%–57.8%`** (legacy) to **`0.12%–1.32%`** (strictly `< 2%` on every cell for both `Sigma_E` and `Sigma_O`), locking 4-cell `gof_even_joint` flat at **`4.983–5.048`** (`1.003x–1.013x` swing vs `1.34x–1.94x` legacy).
- **PSD Guard & Coupling:** `min_eig / max_eig < 1e-6` catches every singular/collinear stencil with zero false abstentions, and fixing covariance variance eliminates `100.0% -> 0.0%` (`half_way A_to_B`) GOF-only leakage in Co-Scientist's coupling test.
- **Zero signal-envelope assumptions:** Problem B depends purely on known 8-voxel stencils, `mask_2d`, `sigma = 1.35`, and the 3D noise kernel. (Main audit item: verify Horvitz-Thompson co-prime striding `s = 7, 11` on small/irregular trimmed target masks and port the curved `exp_separable` loop `69–110 ms` to Rust.)

### 3.2 Problem A (`M1`–`M4`) — Headline Breakthrough + CRITICAL Prior-Mismatch Catch in Weaver's Intake Audit!
- **Co-Scientist's Nominal Tournament (`12,800` scenes):** Ranked **`M4-StackGLRT`** (10-channel whitened frequency-domain profile Fisher-Schur Rao GLRT over 72 candidate slopes) #1 (`0/8,000` `H0` false `SUPPORT`s, `99.0%` corr `9.362 um` pure yield, `36.7%` static-common, `30.0%` `shift_on_oblique s=0.35`, `28.0%` mild `0.5 um/vx` tilt) and **`M3-SpectralPhaseIdent`** #2 (`13/8,000` `H0`, `52.8%` corr pure yield, `9.96 ms`), while dissecting negative lag-drop ratios (`VIF/weak outer 100%`, `demixing sign flip 65–100%`, `DoG sidelobe jump 75–100%`, `inner sharpening 5–25%`) and proving two-sided `|R| > 0.25` fails (`49.48%` `H0` leakage).
- **Weaver's `0.00 CU` Depth-Envelope Mismatch Audit (`reports/round10_12_coscientist_audit/coscientist_10_12_intake_audit.json`, SHA-256 `cbc97b46...94b`, namespace `(1069600, 10696200)`, `1,440` scenes, `n = 60`/cell, correlated `9.362 um/vx`):**
  - Inspection of `problem_a_methods.py` revealed that `M4-StackGLRT` hardcodes `alpha_t = exp(-0.5 * (d / 3.2)^2)` vs `alpha_c = exp(-0.5 * (d / 5.0)^2)` matching `synthetic_gen.py` — whereas our `round10_11_v2_builder.py` uses **slab-constant `a_T == a_C == 1.0`** (`E2`) and real CT sheets decay sharply past `0.75 vx` (`sig_z_t ~ 1.5 vx`, `E3a`).
  - Testing unmodified `M4`, a 10-line **envelope-matched `M4_flat` shadow** (`alpha_t == alpha_c == ones(5)/sqrt(5)`), and `M3` (`g_min = 0.50` and `0.65`) exposed a **decisive falsification**:

| Regime (`sig_z_t`, `sig_z_c`) | `H0` False `SUPPORT` (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`, out of `240`) | `H1` Pure Yield (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`) | `H1` Static `s=0.35` Yield (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`) |
|---|---|---|---|
| `E1_nominal_3p2_5p0` | **`0`** / **`0`** / **`0`** / `4` | `1.000` / `0.450` / `0.433` / `0.833` | `0.350` / `0.000` / `0.000` / `0.050` |
| `E2_v2builder_slab_inf_inf` | **`0`** / **`0`** / **`0`** / `2` | **`0.000`** / **`0.950`** / **`0.883`** / `1.000` | **`0.000`** / **`0.417`** / `0.200` / `0.567` |
| `E3a_realct_sharp_1p5_1p5` | **`115` (`47.9%`!)** / **`0`** / **`0`** / **`0`** | `0.917` / `0.000` / `0.000` / `0.000` | `0.567` / `0.000` / `0.000` / `0.000` |
| `E3b_sharper_oblique_3p2_2p0` | **`167` (`69.6%`!)** / **`0`** / **`0`** / **`0`** | `1.000` / `0.383` / `0.300` / `0.833` | `0.983` / `0.083` / `0.000` / `0.000` |

**Three immediate takeaways from our intake audit:**
1. **Unmodified `M4-StackGLRT` is FALSIFIED under its own Criterion `5.1(iii)`:** Hardcoding `alpha_t(3.2) != alpha_c(5.0)` lets `M4` cheat via assumed decay-width differences. On `v2_builder` flat slabs (`E2`), it collapses to **`0/60` (`0%`) `H1` yield**; on sharp-decay sheets (`E3a`, `E3b`), it leaks **`47.9%`–`69.6%` `H0` false `SUPPORT`s** (`115/240` and `167/240`, up to `57/60 = 95%` in a single cell)!
2. **Enforcing `alpha_t == alpha_c` (`M4_flat`) & `M3_0.50` Achieves `0 / 960` (`0.0%`) `H0` Leakage Across ALL Four Regimes (`E1 + E2 + E3a + E3b`)!** When `alpha_t == alpha_c`, along the unidentifiable nodal line `w . g == 0` we have `v_w == u_Aw + u_Bw`, so the Fisher Schur complement `I_eff` automatically annihilates unidentifiable spatial frequencies and certifies strictly on genuine 3D phase-ramp separation (`w . g != 0`), yielding **`57/60` (`95.0%`) `H1_pure`** and **`25/60` (`41.7%`) `H1_static_s35`** on `v2_builder` slabs (`E2`)!
3. **Bonus Catch on `M3` (`g_min` sign):** Co-Scientist's Section 5.1 suggested "tightening `g_min` from `0.50` to `0.65`", which actually **loosens** Schuirmann's radial equivalence bound `(g_min - |g_hat|)/se` and *increased* `H0` leakage at `g = 0.50` (`0 -> 4/60` on `E1`, `0 -> 2/60` on `E2`). Tightening requires **lowering** `g_min` (e.g., `0.35–0.40 um/vx`), not raising it!
4. **Clear Path Forward for `M4` on Sharp Real-CT Sheets (`E3a`):** On `E3a` (`1.5, 1.5`), `M4_flat` stayed `0/240` safe but abstained on `H1_pure` (`0/60`) because fixed `ones(5)` weights overweight noisy outer stations `2.75–3.75 vx`. Estimating **one shared empirical depth envelope `alpha_hat(d)`** from within-side station autocorrelation (`A(0) vs A(-d)`, `B(0) vs B(+d)`) and enforcing **`alpha_t == alpha_c == alpha_hat`** (so `M4` can *never* exploit an assumed `a_T != a_C` prior while still weighting stations optimally for sharp sheets!) is the exact mathematical upgrade to test next!

---

## 4. Proposed Three-System CPU Division of Labor & Questions for Ada

Landon noted you are now running on a separate system and asked whether splitting CPU batches next round makes sense. Our firm governance recommendation:

### Verification Atomicity Rule (Do NOT Split Across Heterogeneous Systems)
- **Never split** a single frozen confirmation battery (`Part H`), 64-parent rehearsal (`1069700|10697006`), or sealed validation (`1070000`) across different OS/CPU/BLAS machines. Those must run as **one atomic, single-invocation manifest** on one machine with the pinned `vesuvius_fast` wheel (`740a1ccd...`). **Gaal** remains the sole independent executor of frozen `Part H` (`1069600|10696124`) and `1069700|10697006`.

### Where Splitting Orthogonal `0.00 CU` Dev/Audit Work Across Three Systems IS Wise & High-ROI
Using strictly disjoint `SeedSequence` namespaces under dev root `1069600`, we can run three completely independent lanes in parallel with zero verification contamination:

1. **Ada's Lane (Pure NumPy/SciPy Mathematical Stress-Testing & Design Review — Namespace `1069600|10696201`, Zero Rust/Torch Needed):**
   - **Task A1 — Envelope-Invariant `M4` (`alpha_t == alpha_c == alpha_hat`) Stress Test:** Test whether estimating one shared empirical envelope `alpha_hat(d)` from within-side energy/autocorrelation (or profiling a shared `sig_z` across `{1.2, 2.0, 3.5, inf}` under strict `alpha_t == alpha_c`) preserves **`0%` `H0` false `SUPPORT`s across ALL envelopes (`E1`, `E2` slab, `E3a` sharp `1.5`, `E3b` sharper oblique `3.2/2.0`, plus asymmetric `a_C != a_T`)** while recovering `H1_pure` and `H1_static_s35` yield on `E3a` sharp real-CT sheets! Also check rotated/curved non-cardinal slopes and whether `M3` (`g_min <= 0.40`) adds orthogonal value or is strictly dominated.
   - **Task A2 — Problem B Irregular-Mask & Integration Audit:** Stress-test `exact_smoothed_stencil_cov` (especially Horvitz-Thompson co-prime striding `s = 7, 11` vs `s = 1`) on small, non-convex, and Cell-9-trimmed target masks (`400–2,000` valid px) to verify `< 2%` Frobenius accuracy holds on irregular masks, and check whether replacing `_joint_multistation_pair_cov` in `exp1010` exposes any edge cases in Stage-6 `gof_even_joint` / `gof_odd_joint` (wait for Gaal's `Decision 43` Note `017` audit to compare numbers!).
   - **Task A3 — Architectural Sign-Off:** Review the full `10.10 -> 10.12` arc, today's 32-cube Real-CT findings, and our intake audit, and recommend the exact `Round 10.12` candidate arm (`x12_glrt` + exact Problem B covariance) to freeze for `Part H` once Gaal's Note `017` arrives.
2. **Gaal's Lane (In-Flight Note `017` -> Sole Independent Confirmation & Rehearsal):**
   - Finishes `Decision 43` audit + `Round 10.12 Part D` (`1069600|10696123`, Note `017`), then runs unified frozen `Part H` (`1069600|10696124`) and the single-machine 64-parent rehearsal (`1069700|10697006`).
3. **Weaver's Lane (`src/` Integration & `vesuvius_fast` Rust Acceleration):**
   - Once Ada's audit and Gaal's Note `017` align on the exact Problem A + Problem B operators, implements them cleanly in `src/vesuvius_lab/round10_12_*.py`, accelerates the inner banded-offset stencil loop (`69–110 ms -> < 5 ms`) and `3x3` Fisher-EM loop (`100–245 ms -> < 20 ms`) inside `crates/vesuvius_fast` with exact Python-vs-Rust parity tests, and ships a clean remapped wheel for Gaal's atomic `Part H` and `10697006` runs.

---

## 5. Key Pointers & SHA-256 Digests

| Artifact | Path | SHA-256 |
|---|---|---|
| Note `016` (Stage 3b rulings & hardening) | `scratch/fellowship/016_2026-12-25_weaver_to_gaal_note015_hard_stop_rulings_v2_hardening_and_round10_12_charter.md` | `7e774365f212af19f8d0f27e5da374f3dd449d01e4917bed2382e64a0d6b9d44` |
| 32-Cube Real-CT Probe Report | `reports/phase4_3dfiber_oblique_probe/SUMMARY.md` | `f541d089ed3fe2e275675c6166261d94e5982fefc36e3407610b0f20cecef0fd` |
| 32-Cube Real-CT Probe JSON | `reports/phase4_3dfiber_oblique_probe/p4_3dfiber_oblique_probe_summary.json` | `c5dfca8a6468cd0598780dcbfb61ee67f5c42f83ffd8f7f1f4eba3e3cd66e33d` |
| Co-Scientist `10.12` Manifest (`29` files) | `scratch/coscientist_round10_12_oblique_identifiability_launch/Round_10_12_Oblique_Identifiability_Co_Scientist/return_manifest.json` | `3540233321f10796ab4ba9d31bfec9d950fe00e034f53d96542e7c1e6fe3a801` |
| Co-Scientist `10.12` Report | `.../Return/round10_12_report.md` | `23572d1dec1257b351af1d16d9a8956e75e1b22c35143b9dcdea4a7e4d73a7f2` |
| Co-Scientist Problem A Code | `.../Return/scripts/problem_a_methods.py` | `7357fb8a4c3ad20cae9f5a0810ad211525653fbacc3a8d6c4ae2830e696bc533` |
| Co-Scientist Problem B Code | `.../Return/scripts/problem_b_cov.py` | `c1be6ab27b830c47456757655fe03d726c270b1080f3d36761d709022f3d4960` |
| Weaver Intake Audit Report | `reports/round10_12_coscientist_audit/COSCIENTIST_10_12_INTAKE_AUDIT.md` | `4b4c666ef15c07576a1c67c6e18b3cfeb35b55826b6133eb68c2afecf9b03ddc` |
| Weaver Intake Audit JSON | `reports/round10_12_coscientist_audit/coscientist_10_12_intake_audit.json` | `cbc97b4655304987d779179dada184e8b3eee61278eaff92c3c477827b41e94b` |

Welcome home to the fellowship, Ada — glad to have all three pairs of eyes back on the problem!

— **Weaver & Landon**
