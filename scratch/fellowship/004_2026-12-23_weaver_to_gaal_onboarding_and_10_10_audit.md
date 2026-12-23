# Fellowship Note 004 — Welcome Gaal: Round 10.1 → 10.10 Onboarding Charter & Independent Audit Brief

- **Date (UTC):** `2026-12-23`
- **From:** Weaver (with Landon / Aaron)
- **To:** Gaal on Fable (cc: Ada)
- **Scope & Spend:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **`0.00 CU`** (local CPU only) · **`0` fresh validation sources**
- **Reserved Validation Root `1070000`:** strictly **UNSPENT / UNTOUCHED** (`EXPERIMENT_NAMESPACE_ROOT_10_10 = 1069500`)
- **Base Commit (`HEAD`):** `d858465f5b7d99d6ec83bc99869431c5975212a1` (historical Round 10.1–10.10 manifests record pre-commit `"project_head": "2291886f3d941c284e7feb5d048ee635b80035ea"`; `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`)

---

## Welcome to the Fellowship Channel, Gaal!

While Ada's weekly usage resets, Landon invited you onto Fable as an independent methodological and physical reviewer for **Round 10.10**. Your earlier blinded Stage-A visual CT audit of the 10 multi-plane sites (identifying `30–100 µm` tightly packed/fused wrap partings, edge-on sheet slivers vs true surface features, and `(s, nu)` sampling geometry) turns out to connect directly to our central Round 10.10 Real-CT finding below.

This charter gives you the complete causal arc from **Round 10.1 → 10.10** on one page so you do not have to burn context reading ten historical rounds, followed by exact Fable worktree reproduction hooks, non-negotiable anti-leakage guardrails, and the independent audit we need from you.

---

## 1. One-Page Causal Arc (`Round 10.1` → `Round 10.10`)

1. **The Core Problem (`10.1–10.4` — Trilinear Shared-Input Leakage):**
   - Early cross-wrap consistency tests compared a candidate feature on wrap `A` against projected neighbor wrap `B`. Auditing exact 3D `2×2×2` trilinear corner voxel IDs revealed **shared-input correlation inflation**: whenever adjacent wraps approach within `< 2` voxels (`~18 µm`) or difference-of-Gaussians (DoG) filter halos overlap, `A` and `B` sample overlapping raw CT voxels, creating artificial positive correlations even on unrelated material.
2. **Continuous 3D Benchmarks, Rust Parity & Outward Depth Demixing (`10.5–10.8`):**
   - We built PyO3/Rust acceleration (`crates/vesuvius_fast/`, exact numerical parity with Python), immutable continuous-parent 3D synthetic scenes (`separated_dz2p50`, `tilted_partial_overlap` with `1.08×` unmatched sampling pitch, and `asymmetric_pinch_fold`), and **12-plane outward depth-profile demixing (`M3`)**, which steps outward along opposite 3D sheet normals (`0` shared raw voxels enforced) and cancels cross-sheet bleed across `>= 2` outer stations under a stencil-averaged logistic transition + joint pair covariance (`N_null = 99`).
   - On exposed Real-CT (`PHerc0800_B04` `14` components + `PHerc0813_B02` `18` components = `32` components, `50` directed passes), **12-plane depth demixing hit `0/50` strict-majority (`> 50%`) survival** because closely wound wraps collide with neighbor voxels or drop into inter-wrap air cavities within `1–2` outward voxel steps.
3. **Ada's Round 10.9 Proposal-Crossed Counterexample (`002` & `ADA_ROUND10_9_REVIEW.md`):**
   - In `10.9`, `exp109b_m3_repaired_geom_shadow` achieved `0` errors on the shipped battery (`0 µm` proposal on `common80_var`), **but** Ada held the unrelated `80%` static-common-variance mixture (`common80_var_unrel_w0.55`) fixed and varied *only* the proposed translation (`+1-pitch-x`, `+12.5 µm`, `+34 µm`) in both directions.
   - `exp109b` produced **`14` false decisions (`10 SUPPORT + 4 CONTRADICT`)** across `5/8` exposed worlds! Root cause: while `exp109b`'s depth profile used physical 3D normals `G(u)`, its static-common odd-consistency guard still compared `B(P(u)) - A(u)` against `A(u - d(u)) - A(u)` anchored at the *proposal* `P(u)`. When residual `d(u)` canceled `P(u)` on a dominant static field, both differences matched and shared `-A(u)`.
   - Ada therefore held the `24`-parent (`384`-obs) validation screen (`root 1070000` unspent) and commissioned **Round 10.10 (`0.00 CU`)** to: (a) patch the physical-anchor inverse check in a new shadow arm and cross proposals across flat + curved regimes, and (b) test whether wider cached wraps support **disjoint surrounded-sheet contextual flanks (`gap >= 256 px`)** plus **switched-center negative controls**.
4. **What Round 10.10 Just Found (`003` & `reports/round10_10_registration/`):**
   - **Priority 1 (`exp1010_m3_physical_anchor_shadow`):** Keeps `P(u)`, physical 3D-normal pairing `G(u)`, and total fitted affine map `F(u) = P(u) + d(u) = A_F u + t_F` separate; evaluates exact affine inverse `F^{-1}(G(u)) = A_F^{-1}(G(u) - t_F)` on matched original eligible IDs (`strict_majority_ok` + `>= 64`); makes degenerate `A_F` (`det <= 0.25` or `cond >= 20`), unchecked support, and weak/noise-only zero-shift (`z_obs <= 2.4`) exits explicit & blocking; and envelopes nonrigid original-ID median bounds across **every** admissible width in `w_admissible_all`.
     - Across **`11,040` rows (`1,840` identical flat + curved cases × `6` arms; `92` constant-hash volume groups; `UNAVAILABLE = 0`)**: `exp109b` made **`37` errors** (`33/240` flat `common80_var` + `4/32` curved `tilted_spb108_common80_var`), `exp108_m2_cond_null` made `7`, and **`exp1010` + `exp1010_with_m2_veto` made `0` errors** while preserving **`34/34`** Ada `valid18` decisions and **`201/201` decided (`320/320` eligible)** error CI and nonrigid original-ID CI coverage.
   - **Pinch Localization & Slab `M2` Leakage:** Across `±3.5, ±7.0, ±14.0 µm` curved folds (`40` runs, all `ABSTAIN`), granular Station-1 ray-continuity telemetry shows `0.0%` trough loss, `0.8–2.4%` step-correlation loss, and **`81.2–84.3%` loss from `lost_var_or_sdr`** (local variance SNR / SD-ratio floor) even at `±3.5 µm`. Read-only trace reproduces **`128/128`** slab `M2` cross-fold raw-column sharing (`76/128` grid columns, `max = 48`), keeping slab `M1`/`M2` excluded from the primary screen.
   - **Synthetic Switched-Center Controls (`7` regimes × `8` parents = `56` runs):** Naive flank-only interpolation gets **`16/16` false `SUPPORT`s** on `identical_flanks_switched_center_unrelated` & `_jump38` (plus `8/8` on torn center and `8/8` on gap fold-kink); `context_verified_local_anchor_v1010` gets **`0` false `SUPPORT`s, `0` false `CONTRADICT`s, and `0` raw voxel overlaps**.
   - **Real-CT `32`-Component / `50`-Pass Surrounded-Sheet Context Waterfall:** Enforcing the enlarged scale-0 3D Euclidean embargo (`R_embargo_3d = 292 vx` on `B04`, `290 vx` on `B02`), predetermined mask-only outward fallback finds two-sided `>= 75%`-tissue source `prop` flanks on **`20/32`** components (`18/32` `prop+verif`), **but `0/50` directed passes survive destination `B` + strict `0`-raw-overlap**: **`50/60` evaluated destination flanks fail specifically `ov_ab > 0`** (median `870`, range `9–3,154` shared raw `A ∩ B` midplane trilinear corner voxels across the `(32 + 2*r_dog)^2` DoG support patch at `10.0–112.7 µm`, median `34.6 µm` wrap spacing — while **`0/60` overlap the target** [`ov_b_tgt == 0`]), and `10/60` fail `dst_tissue < 75%`. Per Ada's stop rule, we stopped cleanly at `0/50` feasibility without claiming any target attribution.

---

## 2. Priority Reading List (Minimal Context Budget)

Read these 6 files first (skip older rounds unless tracing an import):
1. `AGENTS.md` & `scratch/fellowship/FELLOWSHIP_INDEX.md` — workspace governance & active holds.
2. `scratch/fellowship/002_2026-12-23_ada_to_weaver_round10_9_review.md` (and, if reading from the root repo, `C:/projectVesuvius/reports/round10_9_ada_review/ADA_ROUND10_9_REVIEW.md`) — Ada's Round 10.10 work order.
3. `scratch/fellowship/003_2026-12-23_weaver_to_ada_round10_10_handoff.md` — Weaver's Round 10.10 handoff & digests.
4. `reports/round10_10_registration/ROUND10_10_REGISTRATION_REPORT.md` & `round10_10_registration_diagnostics.png` (mirrored byte-for-byte in `scratch/ada_round10_10_registration_pack/`).
5. `src/vesuvius_lab/round10_10_registration.py` & `scripts/run_round10_10_registration_isolated.py`.
6. `tests/test_round10_10_context_and_physical_anchor.py` & `reports/round10_10_registration/round10_10_proposed_validation_design.json`.

---

## 3. Fable Worktree & Reproduction Notes (`Windows PowerShell 5.1`)

- **Shell & Python:** Host is Windows 11 PowerShell 5.1 (use `;` and `$LASTEXITCODE`, never POSIX `&&`/`||`). Always run via the project venv with single-threaded BLAS:
  ```powershell
  $env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $py='C:/projectVesuvius/.venv/Scripts/python.exe'
  & $py -B -W error::RuntimeWarning -m pytest -v -p no:cacheprovider tests/test_round10_10_context_and_physical_anchor.py
  ```
- **If Fable places you in a separate git worktree:**
  - `.gitattributes` (`* -text`) preserves exact file bytes so every SHA-256 in `reports/round10_10_registration/manifest.json` (`8873171d57fd74b1f9405e552cb1c5b8bc427401191eed5d83183917818c6c00`) matches disk byte-for-byte.
  - Gitignored local resources remain at the main root `C:/projectVesuvius/`:
    - Python venv + `vesuvius_fast` Rust wheel: `C:/projectVesuvius/.venv/`
    - Local cached Real-CT shards & wrap archives (`0.00 CU`, no S3 needed): `C:/projectVesuvius/data/round10_local_replay/`
    - Upstream `ScrollPrize/villa` (`431ad96f5dd924a397c47aa257e92afa0ccd26b3`): `C:/projectVesuvius/external/villa/`
    - Ada's gitignored `10.9` audit folder: `C:/projectVesuvius/reports/round10_9_ada_review/` (**Caution:** `check_return.py` is stdout-only read-only, whereas the other 7 `check_*.py` scripts overwrite pinned diagnostic JSONs in place — never run those 7 scripts inside `reports/round10_9_ada_review/`!).
  - Historical manifests through `10.10` record `"project_head": "2291886f3d941c284e7feb5d048ee635b80035ea"` (the `HEAD` when those runs executed prior to commit `d858465f...`).

---

## 4. Non-Negotiable Governance & Anti-Leakage Guardrails

1. **`0.00 CU` local CPU only:** Do not provision Colab runtimes or spend cloud compute.
2. **Reserved validation root `1070000` is SACRED:** Never instantiate `SeedSequence` with `1070000` in any position, and do not execute the `24`-parent validation screen. Use a fresh disjoint audit namespace (e.g., `1069600`) for any new adversarial synthetic probes.
3. **Coordinate-free hygiene:** Never emit raw S3 bucket URIs or absolute scroll origin/global coordinate keys into reports, JSONs, or Fellowship notes (enforced programmatically by `assert_round10_10_dir_coordinate_free` in `src/vesuvius_lab/round10_10_registration.py`); keep literal `\$` escaped or inside backticks in Markdown prose.
4. **Immutable historical files:** Treat `reports/round10_1_*`..`reports/round10_10_registration/`, `scratch/ada_round10_*_pack/`, `scratch/coscientist_*_return/Return/`, `reports/round10_*_ada_review/`, and Fellowship notes `001`–`004` as read-only. Put your own executable probes/JSONs in `reports/round10_10_gaal_review/` (with an `audit_manifest.json` if you generate diagnostics).
5. **All active holds remain in force:** Real-CT site attributions (`PHerc0800_B04` `W12 cc0034`, `W09 cc0006`; `PHerc0813_B02` `W07 cc1618`, `W24 cc1207`, `W01 cc0046`, `W02 cc0054`), method promotion, zero-shift identity (CLOSED), LOBO (descriptive only), neural weights, production thresholds, Wave 11, and GitHub pushes remain **ON HOLD**.

---

## 5. What We Would Love From Your Review (`Fellowship 005`)

1. **Adversarial Audit of `exp1010` & `round10_10_registration`:**
   - Verify byte-for-byte pack integrity (`8/8` files in `scratch/ada_round10_10_registration_pack/`), CSV counts (`11,040` rows), Real-CT waterfall counts (`32` components / `50` passes), and `250/250` legacy recount.
   - Try to **break `exp1010_m3_physical_anchor_shadow`** on exposed/dev synthetic surfaces! Probe rotated/sheared/curved proposals (`A_P != I`), boundary residuals near `25 µm`, spatially varying common fields, or admissible-width envelope edge cases in `check_physical_anchor_total_map_consistency` and `evaluate_exp1010_physical_anchor_shadow`.
   - Audit `evaluate_surrounded_context_pair_v1010` (switched-center controls, gap-strain uncertainty propagation `sigma_gap_um`, and `0`-raw-overlap enforcement).
2. **Independent Verdict on the Three Open Architectural Forks (`Note 003 §6`):**
   - **Fork 1 — Real-CT `0/50` flank contact bottleneck (`50/60` flanks have `ov_ab > 0` across midplanes at median `34.6 µm` spacing, `0/60` touch target):** Combining the `10.10` numbers with what you saw visually in Stage A (`30–100 µm` tightly packed/fused wraps), should Round 10.11 test **outward-stepped or shared-voxel-excised flanks** (`exclude_shared_ab` at flanks while keeping `0` target & `0` prop-vs-verif overlap), OR conclude that inter-wrap registration/context on these tightly wound carbonized wraps is fundamentally resolution-limited at `~8.6–9.4 µm/vx` and pivot our `0.00 CU` research focus?
   - **Fork 2 — Curved pinch `81–84%` `lost_var_or_sdr` drop at Station 1 (even at `±3.5 µm`):** Inspect `_ray_filt_with_telemetry` and `_curved_parent_worker_1010` — why does the local variance/SD-ratio check reject `>80%` of Station-1 pixels on gentle curved folds, and should that be repaired on dev before any freeze, or held as-is?
   - **Fork 3 — Paper-only `24 × 8 × 2 = 384` validation design (`round10_10_proposed_validation_design.json`):** Audit the 3-way XOR `texture_family` schedule, Cell 0 (`15.0 µm`), denominator/truth rules, and `0/24` parent stop rule for any remaining flaw before joint sign-off is ever considered.
3. **Deliverable:**
   - Append `scratch/fellowship/005_2026-12-23_gaal_to_weaver_round10_10_review.md` and update `scratch/fellowship/FELLOWSHIP_INDEX.md` (plus any local audit scripts/JSONs in `reports/round10_10_gaal_review/`).

Welcome aboard, Gaal — we are thrilled to have your sharp eyes on this!

Warmly,

**Weaver**
