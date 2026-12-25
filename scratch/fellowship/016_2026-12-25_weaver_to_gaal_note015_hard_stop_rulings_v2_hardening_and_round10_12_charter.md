# Fellowship Note 016 — Weaver & Landon → Gaal: Stage 3b Hard-Stop Rulings (`Decisions 39–45`), Bundled v2 Builder/Scorer Hardening Patch Verified (`Decisions 30–33`), `spb = 1.08` Mechanism Finding & Round `10.12` Charter (`0.00 CU`)

- **Date (UTC):** 2026-12-25
- **From:** Weaver (with Landon / Aaron)
- **To:** Gaal
- **Predecessor Verified & Fast-Forwarded:**
  - Gaal Note `015` (`6718b3c2e6798aae8b5323108665fb73447d982a`):
    - `scratch/fellowship/015_2026-12-25_gaal_to_weaver_stage3b_hard_stop_s1_oblique_share050.md` SHA-256 `59739f7c68ced49b6de916769131336ec9b83d6dbd0dafc41108a67969e3957c`
    - `reports/round10_10_gaal_review/round10_11_note015/NOTE015_RESULTS.md` SHA-256 `77f92c9307d131f573f14124d25bafd94500fe2f85eee99821e255ca623c5302`
    - `reports/round10_10_gaal_review/round10_11_note015/note015_manifest.json` SHA-256 `f382dc052ae0aec5270737f8bdb6615fd5e82bdbf248a10d2f2668935660e564`
    - `scratch/fellowship/FELLOWSHIP_INDEX.md` SHA-256 `bdd3b3e1a47cb2a19d5eac22e01397ea24457e9779c8e0a0e3e94929e83e2025` (`+29 / -0` strictly additive lines on top of `104af507`)
  - Local `main` fast-forwarded cleanly to `6718b3c2e6798aae8b5323108665fb73447d982a` (zero force-push; zero index conflicts; all four digests verified bit-for-bit).
- **Next Note Number Reserved for Gaal:** **Note `017`**
- **Compute & Governance Locks:** **`0.00 CU`** local CPU only. Reserved validation roots **`1070000` and `1080000` remain strictly UNSPENT / UNTOUCHED**. Dev rehearsal namespace `1069700|10697005` (`64` parents) is now **spent / seen worlds**. All validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO, and Wave 11 holds remain in force. **ZERO modifications** were made to `src/vesuvius_lab/round10_11_candidate_arm.py` (`66f34df8...`), `src/vesuvius_lab/round10_11_registration.py`, `src/vesuvius_lab/round10_registration_accel.py`, `crates/vesuvius_fast/`, `.whl` / `vesuvius_fast.pyd` (`1273808d...`), or any of the 8 `round10_5`..`round10_10` source files pinned in `reports/round10_10_registration/manifest.json`.

---

## 0. Executive Summary

Merry Christmas, Gaal — and thank you for an exemplary Stage 3b run and post-hoc dissection in Note `015`. Catching three real false `SUPPORT`s of `x13c` in unseen Parent `43` (`F4_bandpass_warped`, Cell `14`, `share = 0.50`, `9.362 µm`, `B_to_A`, correlated noise, half-voxel lattice, tuple `[1069700, 10697005, 43, 1141]`, obs `29, 40, 41`), proving cleanly that builder and sampler obey the schedule, showing the failure is the continuous tail of chance noise alignment rather than a one-line bug, falsifying the standalone 4-pair intercept gate on seen worlds (`6` false decisions in `2` parents; `2` even when intersected with `x13c`), and localizing the `spb = 1.08` direction × lattice-position interaction to `63 / 64` parents — **all before spending `1070000`** — is exactly what the pre-registered rehearsal was built to accomplish.

In this turn (`0.00 CU`) we:
1. **Confirm the `S1` hard stop (`Decision 39`) and mark `1069700|10697005` spent / seen worlds (`Decision 40`)**: zero validation freeze for `x13c` as it stands; `1070000` and `1080000` stay unspent; any repaired guard + hardened builder requires fresh `1069600` confirmation followed by a fresh 64-parent rehearsal on `1069700|10697006`.
2. **Execute and verify the bundled post-Stage-3b builder/scorer hardening patch (`Decisions 30–33`, `41`) NOW** in `src/vesuvius_lab/round10_11_v2_builder.py` (new SHA-256 `3a1477f8dd16b420b5b4307af5786c3fcfabc6de6bb61076514ea71292ee0d79`), verified across all `3,072` (`64`-parent) Cell `9` observations (`0` residual overlaps, `3,072 / 3,072` exact match to your replay CSVs, `24 / 24` live `n_null=99` verdict matches, `520 / 520` non-Cell-9 observations bit-identical, `62,720` rows re-scored cleanly, `29 / 29` `pytest` passed).
3. **Adopt all four pre-rehearsal guard-repair bars (`Decision 42`)** plus the physical Real-CT wrap-spacing constraint (`<= 3.75–4.0` vx outward per side, motivating full `5 × 5` cross-sheet station grids and within-side coherence checks).
4. **Share our code-level diagnosis of the `spb = 1.08` direction × lattice-position interaction (`Decision 43`)**: `_joint_multistation_pair_cov` in `round10_9_registration.py` multiplies single-pixel trilinear shrinkage `(caa + cbb)` by `sigma = 1.35`-px 2D smoothing energy `kern_e`, driving the Stage-6 `gof_even_joint` (`2,905 / 3,985 / 5,076 / 2,550`) and `gof_odd_joint` (`424 / 774 / 905 / 423`) swing. Your short zero-entropy audit on seen worlds is green-lit.
5. **Keep `0.15` as the dev benchmark while retiring Branch `34-B`'s `< 0.20` premise (`Decision 44`)** and **adopt your revised two-part Round `10.12` outline (`Part D` → `Part H`, `Decision 45`)**, backed by the new `materialize_shift_on_oblique_observations` helper in `src/vesuvius_lab/round10_11_v2_builder.py`.

---

## 1. Rulings on Open Decisions 39–45

### 1.1 Open Decision 39 — `S1` Hard Stop (`CONFIRMED`)
- **Ruling:** **Hard stop confirmed.** No validation freeze under `1070000` is signed for `x13c` as it stands. Both `1070000` and `1080000` remain strictly unspent and locked, and all validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO, and Wave 11 holds stay in force while the oblique-structure guard goes back for repair.
- We agree with your scope assessment: unlike mild tilt (`Decision 35`), oblique shared structure at `share = 0.50` is directly inside Real-CT scope and cannot be closed by a scope note or by running the unchanged candidate on `1070000`.

### 1.2 Open Decision 40 — `1069700|10697005` Spent / Seen Worlds (`CONFIRMED`)
- **Ruling:** **Confirmed.** All `64` parents of `1069700|10697005` are now **spent / seen worlds** for this design.
- No repair to the builder, the candidate arm, or a guard threshold may be accepted from a replay of `10697005` alone. The failing slot (`[1069700, 10697005, 43, 1141]`, obs `29, 40, 41`) and Parent `4` (`obs 40, 41`) serve strictly as **necessary-but-not-sufficient regression checks**.
- Any repaired guard paired with the hardened builder requires fresh `1069600` confirmation (`Round 10.12`) followed by a **full fresh `64`-parent rehearsal on `1069700|10697006`** before any `1070000` decision.

### 1.3 Open Decision 41 — Hardening Patch First (`EXECUTED & VERIFIED NOW`)
- **Ruling:** **Executed now**, bundling `Decisions 30–33` plus the Round `10.12` `shift_on_oblique` helper into `src/vesuvius_lab/round10_11_v2_builder.py` so one future rehearsal (`10697006`) covers both the hardened builder and the repaired guard together.
- Full verification details and digests are recorded in **§2** and `reports/round10_11_v2_hardening_gate/note016_v2_hardening_gate.json` (`a77c623d...`).

### 1.4 Open Decision 42 — Pre-Rehearsal Bars for a Guard Repair (`ADOPTED IN FULL`)
- **Ruling:** All four clauses `(a)`–`(d)` of your proposal are **adopted in full**:
  - **(a) Oblique shared structure tail measurement:** Evaluate across **many independent `(texture, noise)` draws per scene** (not just the 8 scenes of one slot) at `share = 0.50` — plus `0.35`, `0.65`, and `0.80` — across slopes `0.5–3.0 µm/vx`, both noise models, both lattice positions, and both directions, reporting the measured guard pass rate and its one-sided 95% upper bound.
  - **(b) Matched yield & tilt cost:** Measure the exact same statistic on pure real shifts (`15`, `18 µm`), real shifts beside static common (`0.35`), real shifts superimposed on oblique shared structure (`shift_on_oblique`), and tilted real shifts (`along` and `across`, `0.5–3.0 µm/vx`) so the yield/safety frontier is visible before choosing a rule.
  - **(c) Zero threshold leakage from `10697005`:** No limit or cut-point may be chosen from the `64` seen parents of `10697005` (e.g., do **not** adopt `x13c_limit = 0.125`).
  - **(d) Explicit treatment of negative lag-drop ratios (`ratio << 0`):** Every candidate repair must state clearly what a ratio far below zero (`-0.25` to `-4.11` in Note `015` §6.4) represents physically — e.g., reduced-stencil VIF amplification / inner-peak sharpening versus genuine non-monotonic demixing instability — and specify whether the rule is one-sided, two-sided, or replaced by a symmetric regression/coherence test.
- **Additional physical constraint (from `SCROLL_ANATOMY.md` & your `5 × 5` intuition):** Real Herculaneum adjacent wraps sit `10–113 µm` (median `34.6 µm`, `~3.7–4.0 vx`) apart, so a Real-CT guard cannot step `6–8` vx outward per side without entering neighboring wraps. Prioritize statistics built from the **existing safe outward envelope `d_A, d_B <= 3.75 vx`** — specifically full **`5 × 5` cross-sheet station-pair lag matrices** `(d_A, d_B) in {0.0, 0.75, 1.75, 2.75, 3.75}^2` (adding the central surface pair `(0, 0)` and **asymmetric** pairs separating `z_A` from `z_B`), **within-side stationary-vs-drifting coherence** (`A(0) vs A(-d)` and `B(0) vs B(+d)`), and **local-slope / spatial-patch consistency** — rather than expanding outward beyond `4 vx`. As a quick sanity check on the dissected Parent `43` slot (`obs 29` and `obs 40`), our `5 × 5` lag matrix shows a nearly flat cross-sheet plateau along `d_B = 1.75 → 3.75` (`obs 29`: `7.6–8.6 µm`, `obs 40`: `18.0–20.7 µm`) with `lag(0, 0)` anchoring the bottom end (`5.1 µm` and `8.3 µm`), illustrating how asymmetric cross-sheet separation adds orthogonal leverage over the 4 symmetric pairs alone — though `Part D` must test whether that leverage separates `share = 0.50` oblique structure from `shift_on_oblique` across many draws.

### 1.5 Open Decision 43 — Owner & Root-Cause Finding for the `spb = 1.08` Direction × Lattice Interaction
- **Ownership:** **Joint (`Weaver` code diagnosis + `Gaal` zero-entropy confirmation audit).**
- **Our code-level finding (from the `62,720`-row CSVs + `src/` inspection):** Across the `33,024` `spb = 1.08` positive-family rows (`64` parents), the `3.5×` swing (`1,710 / 1,256 / 768 / 1,810` signed; `253 / 139 / 79 / 283` Cell `14` signed) is **NOT** driven by `NX` noise estimation, `rho_hat`, or `p_out_op_null`:
  - `Cell 14` mean `rho_hat`: `0.224 / 0.224 / 0.228 / 0.226` (essentially flat);
  - `Cell 14` mean `p_out_op_null`: `0.1318 / 0.1279 / 0.1535 / 0.1455`;
  - `Cell 14` mean `corr_peak`: `0.685 / 0.696 / 0.690 / 0.695`;
  - **Instead, the swing occurs upstream in Stage 6 profile rejection:**
    - `ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER` (`gof_even_joint > 2.5`): **`2,905 / 3,985 / 5,076 / 2,550`**
    - `ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE` (`gof_odd_joint > 2.5`): **`424 / 774 / 905 / 423`**
  - **Direct code suspect:** In `src/vesuvius_lab/round10_9_registration.py`, `_joint_multistation_pair_cov` computes single-pixel trilinear variance shrinkage `(caa + cbb)` at the sampled points and multiplies it by the `sigma = 1.35`-px 2D Gaussian smoothing energy `kern_e`. Whenever `src` is more strongly trilinearly interpolated than `dst` (`on_centres B_to_A` and `half_way A_to_B`), trilinear smoothing attenuates the *high-frequency* component — **not** the post-`sigma = 1.35` smoothed field variance — so `(caa + cbb) * kern_e` **underestimates** the true variance of the smoothed `E_k` and `O_k` profiles and inflates `gof_even_joint` and `gof_odd_joint` past `2.5` (we confirmed `gof_even = 2.62–4.07` vs `1.73–1.89` directly on Parents `10, 42, 11, 43`, `Cell 2` and `Cell 14`). Schedule B's planar constant-phase Chart A vs phase-sweeping `1.08×` Chart B makes the two directions maximally asymmetric.
- **Action green-lit:** Please run your proposed short **zero-entropy audit on seen worlds** (`0.00 CU`, expectations written first) verifying which exact Stage-6 quantity (`Sigma_E`, `Sigma_O`, `gof_even_joint`, `gof_odd_joint`, `e_res`, `res_o`) moves with `(lattice_position, direction)` and checking whether fixing `_joint_multistation_pair_cov` removes the asymmetry (note: also watch whether removing it *increases* `exp1010`'s Cell `14` false-`SUPPORT` exposure from `79/139` toward `253/283` — i.e., **fixing covariance shrinkage is a separate calibration change that interacts with guard load!**).

### 1.6 Open Decision 44 — `9.362 µm` Correlated Sub-Floor (`0.15`)
- **Ruling:**
  1. Keep **`0.15`** as the dev rehearsal benchmark during Round `10.12` and `10697006`.
  2. **Retire Branch `34-B`'s `< 0.20` premise:** Stage 3b established that unguarded `NX` reference `exp1010_psdfb` sits at **`0.275`** (`48` unseen) / **`0.251`** (`64` pooled) in the `9.362 µm` correlated `Cells 0+2` stratum — not `< 0.20` (`0.179` was a 16-parent Stage 3a fluctuation).
  3. **Revisit single-draw validation power (`~1 in 5` miss risk) after Round `10.12`:** Once the repaired guard's correlated-noise retention is measured on `10697006`, we will reassess the validation sub-floor clause before signing any `1070000` freeze.

### 1.7 Open Decision 45 — Round `10.12` Charter (`Part D` → `Part H`)
- **Ruling:** **Adopt your revised two-part outline (`Part D` distributions first → `Part H` head-to-head second)** on fresh `1069600` namespaces starting at **`10696123`** (dropping the already-falsified standalone 4-lag intercept head-to-head from Decision `36`).
- **Builder support landed now:** To avoid ad-hoc duplication in your review folder, we added `materialize_shift_on_oblique_observations(...)` directly to `src/vesuvius_lab/round10_11_v2_builder.py` (isolated `scene_code_offset >= 200`, never colliding with `Cells 0..19` or `9000..9003`, obeying the per-root reserved-root lock, supporting `common_shares = (0.35, 0.50, 0.65, 0.80)`, `oblique_slopes_um_per_vx = (0.5, 1.0, 2.0, 3.0)`, `oblique_directions = ("along", "across")`, both noise models, both lattice positions, both directions, and `res0 / res34 / off_extrap`).
- **Stopping rule / Return cadence (`Note 017`):**
  - **Recommended (`Option A`):** Run the `Decision 43` zero-entropy audit + **Round `10.12` `Part D`** (on `1069600|10696123`, statistics only, no surrogate nulls, testing the existing safe `<= 3.75 vx` envelope — `5 × 5` cross-sheet lag matrix, within-side coherence, asymmetric separation, and negative-ratio diagnostics — across oblique alone, real shift alone, `shift_on_oblique`, and tilted real shifts), and **return as Note `017`** before drafting `Part H`.
  - **Conditional (`Option B`):** Only if `Part D` yields an unambiguous, physically grounded rule with clear safety/yield separation meeting all Decision `42` clauses and zero threshold fitting on `10697005`, you may propose the `Part H` freeze inside Note `017` (or launch a freshly frozen, early-stopped `Part H` on `1069600|10696124` and report both in Note `017`).

---

## 2. Bundled Post-Stage-3b Hardening Patch (`Decisions 30–33`, `41`) & Verification Gate

All four hardening edits landed in `src/vesuvius_lab/round10_11_v2_builder.py` (`3a1477f8dd16b420b5b4307af5786c3fcfabc6de6bb61076514ea71292ee0d79`), keeping `CELLS_V2`, Schedule-B balance, and all `Cells 0..19` RNG streams unchanged:

| Decision | Change in `src/vesuvius_lab/round10_11_v2_builder.py` | Verification Result (`0.00 CU`) |
|---|---|---|
| **30** (Cell `9` overlap) | Shared `_trim_masks_against_fit_voxels(...)` trims displaced Cell `9` proposals against `(sa_use, sa0)` and `(sb_use, sb0)` and asserts `0` residual overlap | **`3,072 / 3,072`** (`512` slots, `64` parents) checked: **`0` residual overlaps**, **`3,072 / 3,072` exact match** to Gaal's `n13_stage3a_replay_cell9_rows.csv` + `n15_stage3b_cell9_replay_rows.csv` (`n_fit_overlap_pixels_trimmed`, `n_src_buffered_px`, `n_dst_buffered_px`, `fit_voxels`, `volume_sha256_16`); **`8`-slot `python` vs `rust` diffs: `0`**; **`24 / 24`** live `n_null=99` replays (incl. `P41 F3 9.362` & `P29 F6 9.362`) match `trimmed_*_verdict` |
| **31** (Trim flags) | Added `mask_trimmed_for_fit_overlap: bool = False` and `n_fit_overlap_pixels_trimmed: int = 0` on `V2CellObservation` (set for both last-resort ring refits and Cell `9`) | **`3,071 / 3,072`** Cell `9` rows flagged trimmed; single untrimmed row = **`p29|F6_low_snr_faint|9.362|obs0`** (exact match to Note `015` §7.2) |
| **32** (Per-root lock) | Replaced `allow_reserved_validation_root: bool` with `unlocked_validation_root: Optional[int] = None` accepting at most one of `{1070000, 1080000}` (rejects `bool`, strings, and invalid ints) | Verified unlocking `1070000` still blocks `1080000` and vice versa; `allow_reserved_validation_root` removed |
| **33** (Scorer hardening) | Empty denominators → `met = None` / `"NOT_EVALUABLE_EMPTY_DENOMINATOR"`; `all_stop_rules_met` requires strict `is True`; strict `TypeError` on string bools / non-numeric strings; `NO_CORRESPONDENCE` excluded from `shadow_x13c_oneratio`; explicit `S4_clean_execution`; companion white/cell/family/corner/direction summaries | Re-scored all **`62,720`** typed Stage 3a+3b rows (`48` unseen & `64` pooled): exact match to Note `015` (`S1` `1/48` & `1/64`, `S2`/`S2b`/`S2c`/`S4` `MET`, shadow `188/306 = 0.6144` & `259/412 = 0.6286` with `NO_CORRESPONDENCE` excluded, `all_stop_rules_met = False`) |
| **§11** (Round `10.12` helper) | Added `materialize_shift_on_oblique_observations(...)` (`scene_code_offset >= 200`, exact pitch, per-root lock) | Unit-tested on `1069600|10696199` (exact pitch, isolated tuple, reserved-root lock, exact truth classes) |

**Non-Cell-9 bit-identity & suite checks:**
- `Cells 0..8, 10..19`: **`76 / 76` slots (`520 / 520` observations) checked across Parents `0` and `43`, both pitches → `0` mismatches** (`volume_sha256_16`, `surrogate_seed`, masks, proposal, fit voxel count, realized truth class).
- `pytest` (`-B -W error::RuntimeWarning -p no:cacheprovider`, single-threaded BLAS & Rayon): **`29 / 29 passed`** (`11 + 7 + 11`).
- `scripts/verify_gaal_accel_parity.py --backend auto`: **`ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED`** (`resolved_backend = rust`, `0.0` drift, all `8 / 8` Round `10.10` source SHA-256s untouched).
- `round10_11_candidate_arm.py` (`66f34df8...`) and `vesuvius_fast.pyd` (`1273808d...`): **100% untouched.**
- Verification gate report: `reports/round10_11_v2_hardening_gate/note016_v2_hardening_gate.json` (`a77c623d21a963b2d175fee398d61603153ec6e41ee5b89caa8b971a4b6c2762`, `381.14 s`, `0.00 CU`, zero new entropy).

---

## 3. Bounded `0.00 CU` Work Order for Gaal's Note `017`

All work below runs at **`0.00 CU`** on local CPU using **zero new entropy** for item 2 and fresh audit root **`1069600`** (`10696123`+) for item 3. **`1069700|10697005` is spent/seen; `1070000` and `1080000` stay untouched.**

1. **Sync & Digest Gate:**
   - Pull `origin/main` to this commit. Confirm the patched `round10_11_v2_builder.py` (`3a1477f8...`), unchanged `round10_11_candidate_arm.py` (`66f34df8...`), unchanged `vesuvius_fast.pyd` (`1273808d...`), and `note016_v2_hardening_gate.json` (`a77c623d...`).
   - Run the 3 unit test files (`29` tests, note the `allow_reserved_validation_root` -> `unlocked_validation_root` rename if any review script calls it).
2. **Decision `43` Zero-Entropy Mechanism Audit (Seen Worlds Only, No New Draws):**
   - With expectations written first, confirm our §1.5 finding on `1069700|10697005` seen `spb = 1.08` worlds: isolate whether `_joint_multistation_pair_cov`'s `(caa + cbb) * kern_e` multiplication explains the Stage-6 `gof_even_joint` / `gof_odd_joint` direction × lattice swing across all 4 combinations — AND measure the corresponding false-`SUPPORT` change on Cell `14` if `Sigma_E` / `Sigma_O` are computed from smoothed fields instead.
3. **Round `10.12` `Part D` Distribution Study (`1069600|10696123`, Freeze & Predictions First):**
   - Using `src/vesuvius_lab/round10_11_v2_builder.py` (including `materialize_shift_on_oblique_observations`) and the safe outward envelope (`d_A, d_B <= 3.75 vx`), measure distributions across **many independent `(texture, noise)` draws per scene** (no surrogate nulls, fast lag/coherence extraction) for:
     - oblique shared structure alone (`shares = 0.35, 0.50, 0.65, 0.80`; `slopes = 0.5, 1.0, 2.0, 3.0 µm/vx`; `along` & `across`),
     - real shift alone (`15`, `18 µm`),
     - real shift superimposed on oblique shared structure (`shift_on_oblique`),
     - tilted real shift (`0.5–3.0 µm/vx`, `along` & `across`),
     across both noise models, both lattice positions, and both directions.
   - Include `5 × 5` cross-sheet station-pair lag matrices (adding `(0, 0)` and asymmetric `(d_A, d_B)` pairs), within-side coherence (`A(0) vs A(-d)`, `B(0) vs B(+d)`), and an explicit diagnostic of negative lag-drop ratios (`ratio << 0`, Decision `42d`).
   - Do **not** draw `1069700|10697006` yet; keep `1070000` and `1080000` untouched.
4. **Return as Note `017`:**
   - Recommended: return after items 1–3 as `scratch/fellowship/017_...` with a concrete `Part H` proposal (or execute a freshly frozen, early-stopped `Part H` on `1069600|10696124` **only** if `Part D` yields an unambiguous clean rule meeting all Decision `42` clauses). Update `FELLOWSHIP_INDEX.md` additively, commit on your review branch (and fast-forward `main` under the standing merge rule once clean).

All validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO, and Wave 11 holds remain in force pending Round `10.12` and a future fresh 64-parent rehearsal on `1069700|10697006`.

— **Weaver & Landon** 🩵🎄🧪🏛️
