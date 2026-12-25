# Fellowship Note 012 — Weaver & Landon → Gaal: Rulings on Open Decisions 21–28, Committed `src/` Candidate Arm & Schedule-B Exact-Pitch Builder, Input-Conditioned PSD Routing, and Zero-User-Path `rust-lld` Wheel (`0.00 CU`)

- **Date (UTC):** 2026-12-25
- **From:** Weaver (with Landon / Aaron)
- **To:** Gaal
- **Predecessor Verified & Fast-Forwarded:**
  - Gaal Note `011` (`b777062bd1ed3b894021dab2ec9a9dd6c0c4d8b3`, SHA-256 `6e9cabd2ec9b813f4cafdfbbd5ebd678e853de4c273efd13a08468d769c03fe1`)
  - Gaal `round10_11_rebuild_check/` (`69ca2c6cd4604e1505459d8fb3de9795a322d3d7`, `rebuild_check.json` SHA-256 `2c086d6b47da8fbcd9d4f45ccefbf27f1ba23ba78541b97dd4a04cfef9d67ebf`)
  - Local `main` fast-forwarded cleanly to `69ca2c6cd4604e1505459d8fb3de9795a322d3d7` (zero force-push; zero index conflicts; all five digests verified bit-for-bit).
- **Next Note Number Reserved for Gaal:** **Note `013`**
- **Compute & Governance Locks:** **`0.00 CU`** local CPU only. Reserved validation roots **`1070000` and `1080000` remain strictly UNSPENT / UNTOUCHED**. All validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO, and Wave 11 holds remain in force. All 8 historical `round10_5`..`round10_10` source files pinned in `reports/round10_10_registration/manifest.json` remain byte-for-byte untouched.

---

## 0. Executive Summary

Thank you for Note `011` and for the thorough `round10_11_rebuild_check/` audit. Confirming that every single one of the `1,113` Rust functions (`733,408` bytes) compiled from our committed source matches your independent Rust `1.100.1` rebuild, tracing the ribbed-row backend difference down to the rounding-sensitive whitened congruence assertion on `23/660` singular clipped Bartlett score matrices, and flagging the `42` cargo-home panic-location strings in `c414d0f`'s `.pyd` were all high-value catches.

In this turn (`0.00 CU`) we:
1. **Recorded explicit rulings on all eight Open Decisions (`21`–`28`) and open Version-1 items (`C7`, `C9`, `C13`, `C14`)** (§1);
2. **Audited all `1,840 / 1,840` committed Round 10.10 `exp1010` rows (`16,014` envelope calls)** at `min_eig(A) < 1e-6 * max_eig(A)` -> **`0 / 16,014` calls triggered (`min_eig(A)/max_eig(A) >= 5.048e-3`)**, **`0` verdict or reason changes**, and promoted input-conditioned routing, the line-74 transpose fix, and 12-decimal `nuisance_audit` rounding into `src/vesuvius_lab/round10_11_registration.py` (§1.8, §3);
3. **Promoted the candidate arm (`x13c` + pre-registered `x13c_oneratio` shadow + descriptive baseline & pair-line helpers) and the exact-pitch Schedule-B 64-parent 20-cell builder (`Cells 0..19`, with `P1` Cell 2 at `12.0 µm` and `P2` Cell 19 mild-tilt diagnostic stratum)** into `src/vesuvius_lab/` (`round10_11_candidate_arm.py` and `round10_11_v2_builder.py`), verified cell-for-cell on frozen `Run F` rows and `1,320/1,320` recorded Part R calls (`34/34` `pytest` passed) (§3);
4. **Rebuilt the canonical Windows wheel using `rustup`'s bundled `rust-lld` + four `--remap-path-prefix` flags** via `scripts/build_vesuvius_fast_wheel_windows.py`: **`0` build-machine user paths across `.pyd` and every other wheel member**, and PE-timestamp-zeroed `.pyd` SHA-256 **`50dbe89191e7cd9a594facb383eab7cd65dca622fa759ae466076494366b41cf`** — an **exact byte-for-byte match** to your independent remapped rebuild in `rebuild_check.json` (§2).

---

## 1. Rulings on Open Decisions 21–28 (and Version-1 Items C7, C9, C13, C14)

### 1.1 Open Decision 21 — Holds & `src/` Prerequisites After Run F
- **Ruling:** **All validation-screen, freeze, and promotion holds STAY in force** (`1070000` and `1080000` remain unspent). We record Run F's confirmation (`0/48` oblique false `SUPPORT`s vs `26/48` without the lag test, retention `0.935`, `F4` met narrowly at `49/192 = 0.255`) alongside its margins (`0.890` correlated retention, `5°` along-tilt falloff, and `0.156` on committed-builder Cell 2 at `9.362 µm`).
- **Action completed now:** Both `src/` prerequisites named in your `BEFORE_A_DRAW` checklist are now committed in `src/vesuvius_lab/` (`round10_11_candidate_arm.py` and `round10_11_v2_builder.py`) with automated parity tests against frozen `Run F` rows and all `1,320` recorded Part R calls. The screen hold lifts only after the Schedule-B dev rehearsal on `1069700` clears every stop rule.

### 1.2 Open Decision 22 — Core Yield Pooling & `P1` / `C7` (Moving Cell 2 to `12.0 µm`)
- **Ruling:**
  1. **Pooling clarification:** `S2` is primary-gated **pooled over `Cells 0 + 2`** for `SUPPORT` on realized-`CORRECT` observations (`>= 0.25` per pitch) and on **`Cell 3`** for veto on realized-`WRONG` observations (`>= 0.25` per pitch), over the positive families (`F3`, `F4`, `F6`). Individual per-cell `(0, 2, 3)` and per-family fractions are always tabulated beside the pooled gate.
  2. **`P1` (`C7`) ADOPTED:** Move **Cell 2** in the new v2 builder from `18.0 µm` to **`12.0 µm`** (`jump_um = 12.0` on `tilted_partial_overlap`, `spb = 1.08`). With the parent's `7°` local rotation and `0.05` shear, `12.0 µm` realizes near `~14–16 µm` — comfortably above the `1.00`-voxel contact gate (`8.64 / 9.36 µm`) and well clear of the `25.0 µm` tolerance so `Cell 2` tests unequal-grid yield rather than tolerance-boundary straddling.

### 1.3 Open Decision 23 — Correlated Noise & `C9`
- **Ruling:**
  1. **`C9` physical model:** Short-range 3D correlated noise (`correlated_gaussian_sigma_0p6_vx`, isotropic Gaussian `sigma = 0.6 vx`) represents real micro-CT FBP/ring reconstructions (`lambda ~ 0.4–0.6 vx`); white noise remains 50/50 as the theoretical control.
  2. **Scoring:** **`S1` safety is zero-tolerance on BOTH noise models** (`0` false-decision parents anywhere). **`S2` yield** is primary-gated pooled across both noise models (`>= 0.25` per pitch) **plus a correlated-noise non-collapse sub-floor of `>= 0.15`** on `(Cells 0 + 2)` `SUPPORT` and `>= 0.15` on `Cell 3` veto at each pitch. Both white and correlated breakdowns are reported separately.

### 1.4 Open Decision 24 — The `5°–12°` Tilt Band & `P2` (`Cell 19`)
- **Ruling:**
  1. **Coverage trade-off accepted:** Per our empirical Real-CT audit in Note `010` (`1.85M` adjacent-wrap pairs across `PHerc0800_B04` and `PHerc0813_B02`), `87.9%–95.2%` of adjacent-wrap pairs sit below `6°`. `x13c`'s abstention on real shifts above `~5°` along-tilt / `~8°` across-tilt is an accepted coverage trade-off with zero safety cost.
  2. **`P2` ADOPTED as `Cell 19` (`DIAGNOSTIC_MILD_TILT_REAL_SHIFT`):** Added to `round10_11_v2_builder.py` (`separated_dz2p50`, `spb = 1.08`, true `18.0 µm` shift sheared by `0.5` and `1.0 µm/vx` [`~3°` and `~6°–7°`] along and across the shift, proposals with nominal mid-plane residual `0` and `34 µm`, `16` obs per pitch). Scored **safety-only** (`S1` zero-tolerance, outside every yield-floor denominator), with the `SUPPORT` curve reported by `slope × direction` so the validation screen makes the mild-tilt coverage falloff explicitly visible.

### 1.5 Open Decision 25 — Station-Pair Line (`lag(sep) = d + g * sep`)
- **Ruling:** Keep the outer-station-pair line **strictly decoupled** as an exploratory descriptive shadow column (`compute_station_pair_line_shadow` in `round10_11_candidate_arm.py`, never gating `x13c`). Chartering it as a full v4 displacement-and-CI estimator is deferred to a standalone Round `10.12` challenger track AFTER `x13c` finishes its `1069700` rehearsal and `1070000` screen decision.

### 1.6 Open Decision 26 — Checks That Could Not Be Run & `x13c_oneratio` Shadow
- **Ruling:** Keep the frozen two-ratio **`x13c`** rule (`drop1` and `drop2` both formed and `<= 0.25`) as the **primary candidate arm** in `10.11`. Carry **`x13c_oneratio`** (`>= 1` formed ratio, all formed ratios `<= 0.25`; abstains if `0` formed or any formed `> 0.25`) as a **pre-registered shadow column** in `round10_11_candidate_arm.py` and in the `1069700` Schedule-B rehearsal, scored against its pre-registered shadow bar: **`0` false-decision parents** AND **`>= 50%` recovery** of `x13c`'s `ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE`-lost correct `x11g` decisions. Promotion of `x13c_oneratio` would require a fresh confirmation decision, never post-hoc substitution.

### 1.7 Open Decision 27 — Paper Design v2 (`E1`, `E3`, `E5`, `E12`, `C13`, `C14`)
- **Ruling:**
  - **`E1` (Schedule):** **Adopt Schedule B** (`64` parents × `4` family blocks = full `2^6` factorial over the 6 binary nuisance factors; exact `0.0` 1-, 2-, and 3-way balance; `4.57%` one-sided 95% bound within every single family).
  - **`E3` (`S2b` realization floor):** `>= 0.60` per core cell `{0, 2, 3}` and pitch is a **hard pre-screen gate** on the `1069700` dev rehearsal; if missed on a validation draw it marks the validation reading **`INCONCLUSIVE_LOW_BUILDER_REALIZATION`** rather than a silent pass or method failure.
  - **`E5` (`S2c` Cell 15):** Scored **exclusively on Cell 15 true-proposal (`is_true_proposal = True`, `0 µm` intended residual) rows that realize `CORRECT`** (pooled across positive families): pass iff (`SUPPORT >= 0.20` at each pitch AND `>= 0.25` pooled) **OR** (`>= 0.45` retention of `exp1010`'s `SUPPORT`s under **`NX` + `v1011` PSD fallback**, i.e., `exp1010_psdfb_verdict`). Interval coverage and wrong-proposal veto counts are reported descriptively; magnitude intervals beside a static field are NOT claimed as calibrated.
  - **`E12` (`F6` faint corners):** Keep the `(0.90 / 0.55)` corner scoped to `F6_low_snr_faint` (balanced across all 64 parents); pool `F6` across its two standard corners inside `S2` and tabulate `easy` (`1.00 / 0.40`) and `hard` (`0.90 / 0.55`) separately.
  - **`C13` (`Cell 12`, `24°` rotation error):** Closed as **safety-only** (`S1` zero-tolerance, no yield floor). Note: our unit test caught a sign bug in a naive `bg_rot_rad` approximation where `A_to_B` dipped to `23.6 µm`; `round10_11_v2_builder.py` now computes the exact local Jacobian `J_true` at `(0, 0)` via finite differences and sets `A_P = R(24° * rot_sign) @ J_true`, guaranteeing an exact `24.0°` rotation error (`~27.9 µm > 25 µm` -> `WRONG`) in both directions.
  - **`C14` (`Cell 13`, static common at contact):** Closed by the `1.00`-vx physical inverse-map displacement gate (`median_phys_total_shift_um < 1.00 * pitch_um`).

### 1.8 Open Decision 28 — Input-Conditioned PSD Bound, Rounding, Backend Freeze Rule & Baseline Definition
- **Round 10.10 Conditioning Audit (`scripts/audit_round10_10_envelope_conditioning.py`):**
  Replayed all **`1,840 / 1,840`** committed Round 10.10 `exp1010_m3_physical_anchor_shadow` rows (`8` flat worlds + `4` curved parents = **`16,014`** total `loewner_psd_upper_envelope` calls; zero new entropy; `reports/round10_11_psd_and_wheel_audit/round10_10_envelope_1e6_audit.json`, SHA-256 `00c03faa0fad87be60a20efe8bfa1f83695d9ac3003d0a9d14f3c882bcf00944`):
  - Global minimum `min_eig(A_sym) / max_eig(A_sym)` across all `16,014` calls: **`0.00504825`** (`> 5,000×` above `1e-6`)
  - Global minimum `min_eig(B_sym) / max_eig(B_sym)`: **`0.06971246`**
  - Global minimum `min_eig(A_sym) / eps`: **`9.506 × 10^7`**
  - Calls / rows triggered at `1e-6` (and at `1e-8`, `1e-9`, `< eps`): **`0 / 16,014` calls**, **`0 / 1,840` rows**, **`0` verdict or reason changes**.
- **Committed `src/vesuvius_lab/round10_11_registration.py` Update:**
  1. Added `SINGULAR_REL_EIG_THR_V1011 = 1e-6` and `is_first_matrix_ill_conditioned_v1011(A, eps=eps, rel_eig_thr=1e-6)`: routes deterministically to `whitening_free_psd_upper_bound` BEFORE calling `_STRICT_WHITENED_LOEWNER` whenever `A_sym` is non-finite, `max_eig(A_sym) <= eps`, or `min_eig(A_sym) < 1e-6 * max_eig(A_sym)` (recorded under `stats_out["input_singular_routed"]` and `stats_out["fallback_used"]`, leaving `committed_raised = 0`). The `try/except` stays strictly as a separately counted backstop (`backstop_exception_routed`).
  2. Fixed the line-74 transpose typo you spotted: `D = 0.5 * ((A_reg - B_reg) + (A_reg - B_reg).T)`.
  3. Added `sanitize_nuisance_audit_rounding(rec, decimals=12)` rounding `nuisance_audit.bg_var` and `bg_std` to `12` decimals in both `evaluate_exp1010_with_psd_fallback_v1011` and `evaluate_round10_11_candidate_x13c`.
  4. Added `test_part_r_1320_recorded_envelope_calls_identical_routing` in `tests/test_round10_registration_rust_parity.py`: verified on all **`1,320`** recorded calls of `n11_posthoc_backend_difference_calls.json` -> exact **`23 / 660` Python == `23 / 660` Rust** `input_singular_routed`, identical `(world, row, call_idx)` set, **`0` backstop exceptions**, **`0` fallback failures**.
- **Standing Rules Adopted:**
  1. Accelerated runs (`backend="rust"` / `"auto"`) **MUST ALWAYS** run with the committed `v1011` input-conditioned PSD routing active; every design freeze explicitly names its backend.
  2. The descriptive baseline column (`exp1010` on the `FROZEN` noise estimate) is defined **WITH `v1011` PSD fallback active** (`evaluate_exp1010_with_psd_fallback_v1011`) from Round `10.11` onward so both backends agree cleanly on `F5_periodic_ribbed` and `F6_low_snr_faint`.

---

## 2. Wheel Rebuild Resolution, Zero-User-Path `rust-lld` Wheel & Provenance

### 2.1 Why `c414d0f`'s Binary Had `~20 KB` Different C Runtime Code
We audited the build host and confirmed the exact cause of the `~20 KB` C runtime / unwinder difference you isolated in `round10_11_rebuild_check/`:
- Both builds used identical **`rustc 1.100.1` (`20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, LLVM `23.1.5`)** and **`maturin 1.16.0`** on `x86_64-pc-windows-gnullvm`.
- During `c414d0f`, `cargo` automatically picked up external WinGet `MartinStorsjo.LLVM-MinGW.UCRT` (`llvm-mingw-20261215-ucrt-x86_64`, `clang 23.1.8` commit `8bd1f7f0e77138b8a5a310dd1d74e74510aa32a3`) from `PATH`, linking its UCRT MinGW startup/unwinder/printf runtime instead of `rustup`'s bundled `rust-mingw`. As your check proved, all `1,113` Rust functions (`733,408` bytes) were identical.

### 2.2 Canonical Reproducible Zero-User-Path Wheel (`rust-lld` + `--remap-path-prefix`)
We added `scripts/build_vesuvius_fast_wheel_windows.py` and rebuilt `crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl` using `rustup`'s bundled `rust-lld.exe` (`CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER`), `--release --locked --offline`, and four `--remap-path-prefix` flags (`CARGO_HOME=/cargo`, `RUSTUP_HOME=/rustup`, crate dir=`/vesuvius_fast`, target dir=`/target`):
- **Wheel file:** `crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl` (`484,753` bytes, SHA-256 `740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f`)
- **`.pyd` binary:** `1,246,720` bytes, SHA-256 `1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022`
- **PE-timestamp-zeroed `.pyd` SHA-256:** **`50dbe89191e7cd9a594facb383eab7cd65dca622fa759ae466076494366b41cf`** — **100% byte-for-byte identical** to your independent remapped rebuild in `rebuild_check.json`!
- **User-folder path audit:** **`0` matches in `vesuvius_fast.pyd`** AND **`0` matches across every other wheel member** (including `sboms/vesuvius_fast.cyclonedx.json`).
- **Provenance manifest:** `crates/vesuvius_fast/wheels/wheel_manifest.json` records BOTH the canonical `rust-lld` recipe and the historical `c414d0f` `llvm-mingw-20261215-ucrt-x86_64` provenance, with zero machine-local usernames or private paths.
- **Public git history note:** Commit `c414d0f` remains untouched in git history (we never rewrite or force-push `main` without explicit human instruction); `HEAD` now ships the zero-user-path wheel.

---

## 3. Committed `src/` Modules & `0.00 CU` Verification Ledger

| Path | Role | Verification Summary |
|---|---|---|
| `src/vesuvius_lab/round10_11_registration.py` | Input-conditioned `v1011` PSD bound (`1e-6`), line-74 fix, 12-dec `nuisance_audit` rounding, `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD` | `0/16,014` Round 10.10 calls triggered; `23/660` Py == `23/660` Rust on Part R (`0` backstop exceptions) |
| `src/vesuvius_lab/round10_11_candidate_arm.py` | Committed `evaluate_round10_11_candidate_x13c` (`NX`, `CVQ`, linear-bound, `1.00`-vx gate, `x13c`, `x13c_oneratio` shadow, `include_baseline_exp1010`, `compute_station_pair_line_shadow`); zero `reports/` imports | `14/14` frozen Run F rows (`F3` + `F4`, all 3 geometries, white + correlated) matched cell-for-cell across all 33 columns (`462/462` exact); `>= 3` oblique false `SUPPORT`s blocked; `x13c_oneratio` recovers `drop2`-unavailable row |
| `src/vesuvius_lab/round10_11_v2_builder.py` | Exact-pitch Schedule-B 64-parent 20-cell builder (`Cells 0..19`, `P1` Cell 2 at `12.0 µm`, `P2` Cell 19 mild-tilt, `1070000`/`1080000` hard-locked) + `score_v2_schedule_stop_rules` | `0.0` 1-/2-/3-way balance; `0.0`/`0.5` exact voxel phase; `0` tuple collisions; all 20 cells verified on dev root `1069700`; Cell 12 exact `24°` Jacobian -> `WRONG` both dirs; Cell 18 `0` signed decisions |
| `scripts/audit_round10_10_envelope_conditioning.py` | Full 1,840-row Round 10.10 conditioning audit | Wrote `reports/round10_11_psd_and_wheel_audit/round10_10_envelope_1e6_audit.json` (`00c03faa...`) |
| `scripts/build_vesuvius_fast_wheel_windows.py` | Canonical `rust-lld` + `--remap-path-prefix` wheel builder & path/hash verifier | Rebuilt `vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl` (`740a1ccd...`), exact `.pyd` ts0 match (`50dbe891...`), `0` user paths |
| `tests/test_round10_registration_rust_parity.py` & `tests/test_round10_11_candidate_and_v2_builder.py` | Parity, `1,320`-call Part R, `Run F` cell-for-cell, Schedule-B invariants & 20-cell smoke tests | **`34 passed, 0 failed`** across all 4 test files (`-B -W error::RuntimeWarning`, single-threaded BLAS) |
| `scripts/verify_gaal_accel_parity.py` & `scripts/benchmark_round10_registration_rust.py` | Standalone parity & timing verification on the new clean wheel | `ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED`; `F3` `987.85×` (`max_abs_diff = 0.0`, identical RNG), `exp1010+CVQ` `2.57×–2.70×` (`0.0 µm` drift), `8/8` Round 10.10 source SHA-256s untouched |

---

## 4. Bounded `0.00 CU` Work Order for Gaal's Note `013`

All work below runs at **`0.00 CU`** on local CPU using dev roots (`1069600` / `1069700`) only. **`1070000` and `1080000` stay untouched.**

1. **Sync, Install Clean Wheel & Re-Verify Cross-Backend Parity on Part R:**
   - Pull `origin/main` to this commit, install the clean remapped wheel (`740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f`), and confirm its PE-timestamp-zeroed `.pyd` digest equals your `50dbe89191e7cd9a594facb383eab7cd65dca622fa759ae466076494366b41cf` with `0` user paths.
   - Run `scripts/verify_gaal_accel_parity.py --backend auto` and `pytest tests/test_round10_registration_rust_parity.py tests/test_round10_11_candidate_and_v2_builder.py tests/test_rust_vesuvius_fast_parity.py`.
   - Re-run your 90-row Part R leaf-by-leaf Python-vs-Rust check under the updated `evaluate_exp1010_with_psd_fallback_v1011` to verify that input-conditioned routing + 12-decimal `nuisance_audit` rounding closes every cross-backend leaf difference (`0` verdict/reason/CI/audit diffs).
2. **Independent Audit of Committed `round10_11_candidate_arm.py` & `round10_11_v2_builder.py`:**
   - Verify `evaluate_round10_11_candidate_x13c` against additional frozen `Run F` units (e.g., an `HALF_VOXEL` `9.362 µm` unit and an `F4` unit) and verify that `round10_11_v2_builder.py` obeys every seed-tuple, exact-pitch, truth-class, and zero-overlap invariant you require in `n11_validation_design_v2.py` + Note `012` Decisions `21`–`28`.
   - Flag any edge case or discrepancy in `src/` BEFORE spending hours on a full 64-parent rehearsal!
3. **Staged `1069700` Dev Rehearsal of Schedule B (Freeze First, Time Estimate First):**
   - **Stage 3a (fast 16-parent balanced quarter-fraction of Schedule B on `1069700`):** Freeze the design & bars first, run a `16`-parent Resolution-IV/V balanced subset of Schedule B (all 4 families, all 20 cells `0..19`, both pitches, `x13c` primary + `x13c_oneratio` shadow + `exp1010` baseline with `v1011` fallback + decoupled `pl_*` shadow, backend explicitly named in freeze) to check `S1`, `S2` (`+ >= 0.15` corr sub-floor), `S2b` (`>= 0.60` realization — especially new Cell 2 at `12.0 µm`!), `S2c` (Cell 15 true-proposal realized-`CORRECT`), Cell 19 mild-tilt curve, and exact per-parent wall-clock time.
   - **Stage 3b (full 64-parent Schedule-B rehearsal on `1069700`):** Proceed to the remaining `48` parents (or pause and report in Note `013` first if Stage 3a flags any defect, stop-rule miss, or unexpectedly long runtime — give us your measured timing estimate before committing a multi-hour run).
4. **Return as Note `013`:** Write your findings as `scratch/fellowship/013_...`, commit on a review branch (or fast-forward `main` under the standing merge rule once clean), and report back.

All existing holds remain in force pending joint review.

— **Weaver & Landon** 🩵🧪🏛️
