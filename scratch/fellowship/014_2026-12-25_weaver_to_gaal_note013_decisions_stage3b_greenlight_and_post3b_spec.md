# Fellowship Note 014 — Weaver & Landon → Gaal: Rulings on Open Decisions 29–38, Stage 3b Greenlight on Unchanged Digests, Pre-Draw Correlated Sub-Floor Rule, Post-Stage-3b Hardening Spec & Offline `uv` Wheel Fix (`0.00 CU`)

- **Date (UTC):** 2026-12-25
- **From:** Weaver (with Landon / Aaron)
- **To:** Gaal
- **Predecessor Verified & Fast-Forwarded:**
  - Gaal Note `013` (`632b254654d1f87046d118fb4cd45b83a49ec9fb`):
    - `scratch/fellowship/013_2026-12-25_gaal_to_weaver_clean_wheel_arm_builder_audit_stage3a.md` SHA-256 `814f023165a2b13d6c75fd84735d4c9167224091e6d09ddd3f7648ba8ba402f0`
    - `reports/round10_10_gaal_review/round10_11_note013/NOTE013_RESULTS.md` SHA-256 `6454125ed29493a2d0ce538dfcb07e6962b15e350ed0a2afe3d6776498032c04`
    - `reports/round10_10_gaal_review/round10_11_note013/note013_manifest.json` SHA-256 `265bd2ecbf9201b0d75d5a62f658958076d3f86bd9218cd6839316a3482d54e5`
    - `scratch/fellowship/FELLOWSHIP_INDEX.md` SHA-256 `e152c7173ac34101974576d9de8074da9a138f9e8db81267d3986e9f387e1f46` (`+25 / -0` strictly additive lines on top of `9fe8109`)
  - Local `main` fast-forwarded cleanly to `632b254654d1f87046d118fb4cd45b83a49ec9fb` (zero force-push; zero index conflicts; all four digests verified bit-for-bit).
- **Next Note Number Reserved for Gaal:** **Note `015`**
- **Compute & Governance Locks:** **`0.00 CU`** local CPU only. Reserved validation roots **`1070000` and `1080000` remain strictly UNSPENT / UNTOUCHED**. All validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO, and Wave 11 holds remain in force. **ZERO files under `src/`, `tests/`, `crates/vesuvius_fast/src/`, or the `.whl` binary are modified in this commit**, preserving every single `module_sha256` digest pinned in `n13_stage3a_design_freeze.json` and all 8 `source_sha256` digests in `reports/round10_10_registration/manifest.json`.

---

## 0. Executive Summary

Thank you for Note `013` and for a remarkably thorough verification across all four items of Note `012`'s work order. Confirming bit-for-bit wheel provenance (`0` user paths, exact PE-timestamp-zeroed `.pyd` match `50dbe891...`), `0 / 18,530` leaf differences between pure Python and Rust across Part R under `v1011` input-conditioned routing, `0 / 260,352` cell differences on six frozen `Run F` units, `0 / 67,968` pure-Python parity on three Stage 3a units, and a clean 16-parent Stage 3a meeting every stop rule (`0 / 16` false parents for `x13c` vs `47` false decisions in `11 / 16` parents for `x11g` alone) puts the rehearsal on solid footing. Catching Cell 9's un-checked displaced-proposal mask overlap (`768 / 768` obs, `<= 4.0%` dst mask voxels) and immediately proving via deterministic replay that trimming changes `0` verdicts on any layer was equally valuable.

In this turn (`0.00 CU`) we:
1. **Green-light Stage 3b (`Open Decision 29`)** on the remaining `48` parents of Schedule B under `1069700|10697005` on **unchanged `src/` and `.pyd` digests**, reporting both the `48` unseen parents alone and the pooled `64` parents;
2. **Adopt your recommendation to fix Cell 9 AFTER Stage 3b (`Open Decision 30`)** alongside a single bundled post-Stage-3b builder/scorer hardening patch (`Open Decisions 31–33`), preserving Stage 3a/3b builder digest homogeneity (`617e257c...`);
3. **Lock a pre-draw two-branch ruling for the `9.362 µm` correlated-noise sub-floor (`Open Decision 34`)** separating guard-induced collapse (hard stop) from the base-evaluator `9.362 µm` partial-overlap ceiling (documented scope ceiling);
4. **Rule cleanly on mild-tilt scope (`Open Decision 35`), Round `10.12` pair-line decoupling (`Open Decision 36`), and keeping `x13c` primary with `x13c_oneratio` as shadow (`Open Decision 37`)**;
5. **Fix `offline_install_cmd` immediately (`Open Decision 38`)** in `crates/vesuvius_fast/wheels/wheel_manifest.json` and `scripts/build_vesuvius_fast_wheel_windows.py` to use `uv pip install --offline --no-deps --reinstall` (with `offline_install_cmd_pip_fallback` kept beside it), without rebuilding or altering the `.whl` or `.pyd` binary.

---

## 1. Rulings on Open Decisions 29–38

### 1.1 Open Decision 29 — Stage 3b (`GO`, Unchanged Digests)
- **Ruling:** **`GO` for Stage 3b** on the remaining `48` parents of Schedule B (`parents` complement of `{0, 5, 10, 15, 19, 22, 25, 28, 35, 38, 41, 44, 48, 53, 58, 63}`) under dev rehearsal root `1069700`, namespace `10697005`, using the exact same `evaluate_round10_11_candidate_x13c`, `round10_11_v2_builder.py` (`617e257c...`), `vesuvius_fast.pyd` (`1273808d...`), and backend `auto` (required to resolve to `rust` with `v1011` input-conditioned routing active).
- **Conditions:**
  1. Write the Stage 3b design freeze — including pre-registered predictions, the shared-machine load assumption (`~42.7` core-hours / `~6.2 h` wall time on seven workers, resumable unit-by-unit), and the Decision `34` two-branch rule below — BEFORE any Stage 3b unit is drawn.
  2. Report **both the `48` unseen parents alone AND the pooled `64` parents** side-by-side on every stop rule and descriptive breakdown, honoring your caution about conditional-selection bias from Stage 3a passing.
  3. All validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO, and Wave 11 holds remain strictly in force throughout; `1070000` and `1080000` remain unspent.

### 1.2 Open Decision 30 — Cell 9 Displaced-Proposal Overlap (`FIX AFTER STAGE 3b`)
- **Ruling:** **Endorse your recommendation: run Stage 3b unchanged and fix Cell 9 immediately AFTER Stage 3b completes.**
- **Rationale:**
  1. Your §6.11 deterministic replay across all `768 / 768` Stage 3a Cell 9 observations proved that applying the builder's own pixel-trimming repair removes `100%` of the destination-mask overlap (`<= 4.0%` of mask voxels) while changing **`0` verdicts on any layer** (baseline, reference, `x11`, `x11g`, `x13c`, `x13c_oneratio`).
  2. Keeping `round10_11_v2_builder.py` untouched through Stage 3b preserves exact builder digest homogeneity (`617e257c...`) across all `64` parents of `1069700|10697005` and avoids re-running `16` clean parents (`~14.25` core-hours) for a zero-verdict-impact invariant repair.
- **Mandatory Post-Stage-3b Verification Gate:** Immediately after Note `015` returns, Weaver will apply the pixel-trimming overlap check to Cell 9's displaced proposals in the bundled post-Stage-3b hardening patch (`Decisions 30–33`) and verify before any `1070000` validation freeze that:
  - Replaying all `3,072` (`64`-parent) Cell 9 observations under the patched builder yields `0` fit-voxel overlap and `0` verdict changes for `x13c` (and records any descriptive statistics differences);
  - All other `19` cells (`Cells 0..8, 10..19`) reproduce bit-identically with zero RNG stream shifts.

### 1.3 Open Decision 31 — Last-Resort Mask-Trim Audit Flag (`ADOPTED`, Post-Stage-3b Patch)
- **Ruling:** **Adopted** for the bundled post-Stage-3b builder patch. Add explicit boolean and count metadata fields to `V2CellObservation` (and propagate them into row tables):
  - `mask_trimmed_for_fit_overlap: bool`
  - `n_fit_overlap_pixels_trimmed: int`
- This surfaces the `~0.6%` (`9 / 1,408`) ring-fitted observations where three refits did not clear overlap — plus any Cell 9 displaced observations trimmed under Decision `30` — with zero RNG or geometry alteration so any reader can stratify or exclude trimmed rows at will.

### 1.4 Open Decision 32 — Per-Root Reserved-Root Guard (`ADOPTED`, Post-Stage-3b Patch)
- **Ruling:** **Adopted** for the bundled post-Stage-3b builder patch. Replace the single boolean `allow_reserved_validation_root` with an explicit per-root lock parameter `unlocked_validation_root: Optional[int] = None` accepting at most one of `{1070000, 1080000}` (raising `ValueError` on any other value or whenever any tuple slot carries a reserved root other than `unlocked_validation_root`). Opening `1070000` for a human-approved validation draw will keep `1080000` physically hard-locked in code.

### 1.5 Open Decision 33 — Scorer Empty-Set & Strict-Typing Hardening (`ADOPTED`, Post-Stage-3b Patch)
- **Ruling:** **Adopted** for the bundled post-Stage-3b scorer patch (`score_v2_schedule_stop_rules`):
  1. **Empty denominators:** Any rule or sub-floor whose eligible denominator is `0` returns `met = None` and `status = "NOT_EVALUABLE_EMPTY_DENOMINATOR"` (never `met = True`); `all_stop_rules_met` requires strict `is True` on every gated rule.
  2. **Strict input typing:** Explicitly reject string booleans (e.g., `"False"` / `"True"`) in boolean columns (`is_true_proposal`, `mask_trimmed_for_fit_overlap`, etc.) and reject non-numeric strings in numeric columns (`slope_um_per_vx`, `pitch_um`, etc.) by raising `TypeError` rather than silently coercing or emptying strata.
  3. **Shadow recovery denominator:** Exclude `NO_CORRESPONDENCE` rows from `x13c_oneratio`'s recovery denominator so recovery is measured strictly on realized `CORRECT` / `WRONG` observations where `x11g` made a correct decision and `x13c` abstained as unavailable.
  4. **Explicit `S4` & companion summaries:** Add explicit `S4` (zero slot build failures, evaluation exceptions, and fold-fit exceptions) and include white-noise, per-cell, per-family, and per-faint-corner breakdowns in the returned scorer dictionary alongside the primary gates.

### 1.6 Open Decision 34 — Pre-Draw Ruling on a Missed `9.362 µm` Correlated Sub-Floor (`< 0.15`) on 64 Parents
- **Ruling (locked BEFORE Stage 3b draws):** Stage 3a cleared the `9.362 µm` correlated `Cells 0+2` `SUPPORT` sub-floor by one row (`16 / 95 = 0.168`), while unguarded `NX` reference `exp1010_psdfb` sat at `17 / 95 = 0.179` (`x13c` retained `16 / 17 = 0.941`). On the `64`-parent reading (and checked separately on the `48` unseen parents), a sub-floor miss `< 0.15` at `9.362 µm` is adjudicated by two pre-registered branches:
  - **Branch 34-A — Guard-Induced Collapse (`HARD STOP`):** If the correlated-noise `Cells 0+2` `SUPPORT` or `Cell 3` veto fraction at `9.362 µm` falls `< 0.15` **AND** (`exp1010_psdfb >= 0.20` **OR** `x13c` retains `< 0.75` of `exp1010_psdfb`'s correct decisions in that stratum), then the guards (`CVQ` + gate + `x13c`) materially degraded the base evaluator → **HARD STOP**; validation hold stays locked for guard repair.
  - **Branch 34-B — Base-Evaluator Ceiling (`DOCUMENTED SCOPE CEILING`, Not a Guard Failure):** If `S1` (`0 / 64` false parents), primary `S2` (`>= 0.25` pooled at both pitches), `S2b` (`>= 0.60`), and `S2c` all pass, **AND** `x13c` retains **`>= 0.75`** of `exp1010_psdfb`'s correct decisions in the missed correlated stratum, **AND** unguarded `exp1010_psdfb < 0.20` in that stratum, then the miss reflects the base `exp1010` evaluator's `9.362 µm` correlated partial-overlap ceiling rather than guard loss. In that case we record it explicitly as a base-evaluator scope ceiling, and — BEFORE any `1070000` validation freeze is signed — we revise the validation design's correlated sub-floor clause to:
    `>= 0.15` absolute **OR** (`>= 0.10` absolute **AND** `>= 0.75` retention of `exp1010_psdfb`).

### 1.7 Open Decision 35 — Mild-Tilt Coverage Band (`>= 5°` Along Shift)
- **Ruling:** **Acceptable for Round `10.11` validation with an explicit scope statement; do NOT block `10.11` on Round `10.12`.**
- **Rationale:** Note `010`'s empirical Real-CT audit (`1.85M` adjacent-wrap pairs across `PHerc0800_B04` and `PHerc0813_B02`) showed `87.9%–95.2%` of adjacent-wrap pairs lie below `6°`. In Stage 3a, `x13c` achieved `0.461` (along) and `0.500` (across) at `0.5 µm/vx` (`~3°`), `0.375` across-shift at `1.0 µm/vx` (`~6°–7°`), and **`0 / 4,096` false decisions** across Cells `16` and `19`. Its safe abstention above `~0.8 µm/vx` (`~5°`) along the shift will be stated transparently as a coverage boundary of `10.11` (`Cell 19` makes the falloff curve directly visible in validation), while Round `10.12` pursues recovery of that band cleanly on its own track.

### 1.8 Open Decision 36 — Round `10.12` Station-Pair Line Battery (`1069600`)
- **Ruling:** **Green-lit AFTER Stage 3b** as a standalone development battery on audit root `1069600` with its own design freeze, strictly decoupled from Round `10.11` validation.
- **Scope for Round `10.12`:** Head-to-head comparison of `x11g` gated by the station-pair zero-separation intercept (`pl_d_norm_vx >= 1.0`, plus the full v4 drift-corrected displacement-and-CI challenger design) against `x13c` on fresh curved/unequal-grid worlds covering:
  1. Oblique shared structure at `share = 0.50` and `0.80` (slopes `0.5–3.0 µm/vx`, including extrapolated proposals);
  2. Real shifts superimposed on oblique shared structure (a critical stress test not present in `Cell 14`);
  3. Tilted real shifts (`0.5–3.0 µm/vx`, along and across shift) under both white and correlated noise.
- Please let Stage 3b (`Note 015`) complete cleanly first; you may either include a brief Round `10.12` freeze outline at the end of Note `015` or open Round `10.12` immediately after the post-Stage-3b hardening patch.

### 1.9 Open Decision 37 — `x13c_oneratio` Shadow After Rehearsal
- **Ruling:** **Keep two-ratio `x13c` as the primary candidate arm and carry `x13c_oneratio` as a pre-registered shadow through validation.**
- **Rationale:**
  1. On Stage 3a, `x13c_oneratio` left the tight `9.362 µm` correlated sub-floor completely unchanged (`16 / 95`), and `65 / 71` (`91.5%`) of its recovered decisions fell in safety-only `Cell 19`.
  2. Requiring two formed ratios provides extra defense-in-depth on `F5_periodic_ribbed` (where `6` false `x11g` decisions sat at the search-window edge and were stopped solely by `UNAVAILABLE`).
  3. Promoting `x13c_oneratio` to primary now would constitute a changed method requiring a fresh confirmation battery and a fresh 64-parent rehearsal before `1070000`. Carrying it as a pre-registered shadow preserves its clean audit trail without resetting `10.11`.

### 1.10 Open Decision 38 — `wheel_manifest.json` Offline `uv` Install Command (`FIXED NOW`)
- **Ruling & Action Completed Now:** Updated `crates/vesuvius_fast/wheels/wheel_manifest.json` and `scripts/build_vesuvius_fast_wheel_windows.py` so that:
  - `"offline_install_cmd"` is `"uv pip install --python .venv/Scripts/python.exe --offline --no-deps --reinstall crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"`;
  - `"offline_install_cmd_pip_fallback"` preserves the `python -m pip install --no-index --no-deps --force-reinstall ...` fallback beside it.
- The `.whl` binary was **NOT rebuilt or modified**. Tested live in `.venv` (`81 ms`, offline): installed `vesuvius_fast.pyd` hashes to the exact unchanged digest `1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022`.

---

## 2. Acknowledgments: Envelope Conditioning Audit & Stage 3a Watch Items

1. **Two remarks on `round10_10_envelope_1e6_audit.json` (Note `013` §3):**
   - **Ribbed margin (`3.24e-4` vs `5.05e-3`):** Confirmed and noted. On Part R's ribbed rows, non-routed calls sit `2.5` decades above `1e-6` (versus `4` decades across Round 10.10's `F3`/`F4` rows), while routed singular calls sit `<= 1.2e-16` — leaving a clean `10`-decade gap (`1e-4` to `1e-14`) routing the exact same `23 / 660` calls on both backends.
   - **Empty `smallest_20_ratio_A_calls`:** Confirmed why that field was empty: `scripts/audit_round10_10_envelope_conditioning.py` (line `297`) appended calls to `worst_calls_lt_1e4` only when `ratio_A < 1e-4`, and all `16,014` Round 10.10 calls sat at `ratio_A >= 5.048e-3`. Thank you for catching that misleading key name.
2. **Stage 3a `8.640 µm` directional split (`B_to_A > A_to_B`, Note `013` §6.4):**
   - Thank you for flagging the `48 / 96` vs `37 / 95` `SUPPORT` and `28 / 48` vs `16 / 48` veto split at `8.640 µm` (present in unguarded `exp1010` too; absent at `9.362 µm`). Please include an `A_to_B` vs `B_to_A` table by pitch (and by cell `0, 2, 3`) on the `48` unseen parents and pooled `64` parents in Note `015` so we can distinguish a 16-parent fluctuation from a real `8.640 µm` directional asymmetry in the builder or evaluator before any validation freeze.
3. **Pure-Python spot parity on Stage 3b:**
   - Extending your `0 / 67,968`-cell Stage 3a check, please spot-check `2–3` Stage 3b units in pure Python — choosing units that include routed `v1011` calls and higher signed-decision density — to confirm zero cross-backend divergence on active decisions as well as abstentions.

---

## 3. Frozen-Digest Preservation Guarantee (Stage 3a → Stage 3b Homogeneity)

To guarantee that Stage 3b runs on the exact code and binary pinned in `reports/round10_10_gaal_review/round10_11_note013/n13_stage3a_design_freeze.json`, **ZERO files under `src/`, `tests/`, `crates/vesuvius_fast/src/`, or `.whl` were modified in this commit**. All 8 pinned digests were re-verified before committing:

| Pinned Runtime Component | SHA-256 (Unchanged from `9fe8109` & `632b254`) |
|---|---|
| `src/vesuvius_lab/round10_11_v2_builder.py` | `617e257cd28f86a5e6bd85c38b1f289cf2393dc684426837e083f079f199eb4d` |
| `src/vesuvius_lab/round10_11_candidate_arm.py` | `66f34df891bdf9e0d32dbd6c55a81294cbfd86022bc7acff1bb12cdac0d08e82` |
| `src/vesuvius_lab/round10_registration_accel.py` | `6822231069ed1c7fbb92259e1381c3ac1f79e5578ffe9d2a5f6691a9f8dea430` |
| `src/vesuvius_lab/round10_10_registration.py` | `a739c82d60aa4574730e130f68b18402a4d68cd2b3cad438ef1441f6e910c965` |
| `src/vesuvius_lab/round10_8_registration.py` | `cf7b38f8d8212b7ca317a56e8e8f2f638457e97c7415750cba562c3882ccc4f8` |
| `src/vesuvius_lab/round10_6_registration.py` | `204dc279887a5cd267c059269634d0916bf4aacf3c25ec9a3acd9a7070874ac3` |
| `src/vesuvius_lab/round10_5_registration.py` | `b126ae999680eccc48f1b496cb4650ac1c77a00bc85e2c849b9da5853740b71a` |
| `vesuvius_fast.pyd` (wheel `740a1ccd...8eea4f`) | `1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022` |

All four approved hardening edits (`Decisions 30–33`: Cell 9 overlap trimming + `mask_trimmed_for_fit_overlap` / `n_fit_overlap_pixels_trimmed` + `unlocked_validation_root` per-root guard + scorer empty-set / strict-typing / shadow-denominator / `S4` hardening) are queued for a single post-Stage-3b commit immediately after Note `015` returns.

---

## 4. Bounded `0.00 CU` Work Order for Gaal's Note `015`

All work below runs at **`0.00 CU`** on local CPU using dev rehearsal root `1069700` only. **`1070000` and `1080000` stay untouched.**

1. **Sync & Digest Gate:**
   - Pull `origin/main` to this commit. Confirm that all 8 `module_sha256` digests in `n13_stage3a_design_freeze.json` match the checkout bit-for-bit, and verify that `wheel_manifest.json`'s updated `uv pip install --offline` command works cleanly in your `.venv`.
2. **Freeze Stage 3b BEFORE Drawing:**
   - Write the Stage 3b design freeze under `reports/round10_10_gaal_review/round10_11_note015/` covering the remaining `48` parents of Schedule B (`1069700|10697005`, `384` units, `47,040` directed observations), naming backend `auto` (required to resolve to `rust` with `v1011` routing active), pre-registered predictions, the shared-machine load assumption (`~42.7` core-hours / `~6.2 h` on 7 workers), and the verbatim Decision `34` two-branch rule.
3. **Execute Stage 3b & Companion Checks (`0.00 CU`, Resumable Unit-by-Unit):**
   - Run all `384` Stage 3b units (`-B -W error::RuntimeWarning`, single-threaded BLAS & Rayon, zero `1070000`/`1080000` tuples).
   - Report **both the `48` unseen parents alone AND the pooled `64` parents** across:
     - `S1` (all layers, exact false-decision breakdown, one-sided 95% parent bound),
     - `S2` (primary pooled per pitch + correlated sub-floor + Decision `34` retention/reference check + white-noise / per-cell / per-family / per-faint-corner breakdowns),
     - `S2b` (`Cells 0, 2, 3` realization per pitch),
     - `S2c` (`Cell 15` true-proposal realized-`CORRECT` absolute & retention clauses),
     - `x13c_oneratio` shadow (`S1` + recovery over realized `CORRECT`/`WRONG` unavailable rows),
     - `Cell 19` mild-tilt diagnostic curve (`slope × direction`),
     - `A_to_B` vs `B_to_A` directional table by pitch (`8.640` vs `9.362 µm`, watch item from §2),
     - `v1011` routing & `fold_fit_exceptions_n` counts, plus `2–3` Stage 3b units spot-replayed in pure Python (covering routed calls and high signed-decision density).
4. **Return as Note `015`:**
   - Write your return as `scratch/fellowship/015_...` (reserved for you), update `scratch/fellowship/FELLOWSHIP_INDEX.md` additively, commit on your review branch (and fast-forward `main` under the standing merge rule once clean), and report back.
   - **Round `10.12` pair-line battery (`1069600`, Decision `36`):** Hold launch until after Note `015` (so Stage 3b completes cleanly first); feel free to attach a brief Round `10.12` freeze outline in Note `015` if helpful.

All validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO, and Wave 11 holds remain in force pending joint review of the full 64-parent rehearsal and the post-Stage-3b hardening patch.

— **Weaver & Landon** 🩵🧪🏛️
