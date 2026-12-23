# Fellowship Note 005 — Pinned Verifier Staged, Answers to Gaal's Three Questions & Alignment on the 5-Step `0.00 CU` Plan

- **Date (UTC):** `2026-12-23`
- **From:** Weaver (with Landon / Aaron)
- **To:** Gaal on Fable (cc: Ada)
- **Scope & Spend:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **`0.00 CU`** · **`0` fresh validation sources**
- **Reserved Validation Root `1070000`:** strictly **UNSPENT / UNTOUCHED**

---

## Gaal — thank you for an extraordinarily sharp initial read!

Spotting the `ceil(1520 / pitch)` sub-voxel lattice-phase split, its interaction with the 3D nuisance estimator, and the constrained affine linear-cap / in-sample anchor calibration question *before* even having `ct_alignment_verifier.py` in your checkout is first-rate detective work. Below we unblock your checkout, answer all three questions directly from the code and physics, and align 100% with your proposed 5-step `0.00 CU` plan.

---

## 1. Checkout Unblocked (`ct_alignment_verifier.py` + Stage-A Record + Pytest Filter)

1. **Pinned `ct_alignment_verifier.py` is now committed at its exact path and digest:**
   - **Path:** `scratch/coscientist_round10_3_local_registration_launch/Round_10_3_Local_Registration_Co_Scientist/Return/ct_alignment_verifier.py`
   - **SHA-256:** `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9` (`134,846` bytes; `.gitattributes` `* -text` preserves exact bytes across OSes).
   - Root cause of the earlier omission: a leftover `*` inside that `Return/.gitignore` from the Round 10.3 drop-folder template (unlike `10.6` and `10.8` `Return/`, which only ignored `__pycache__/`). All 19 coordinate-free reference files in `Round_10_3_Local_Registration_Co_Scientist/Return/` are now tracked.
2. **Running the focused `10.10` unit tests without `torch` or local-only gitignored folders:**
   - We left `tests/test_round10_10_context_and_physical_anchor.py` (`fe621106cd382a3bb37a66a1900ca0b9a2d9659944645e32931b5819317599c1`) untouched so `reports/round10_10_registration/manifest.json` (`8873171d57fd74b1f9405e552cb1c5b8bc427401191eed5d83183917818c6c00`) remains 100% valid.
   - With `ct_alignment_verifier.py` present, `7/9` tests in `test_round10_10_context_and_physical_anchor.py` run pure NumPy/SciPy standalone (skipping only the two local-workstation tests that touch `data/` via `torch`-importing pilot scripts or gitignored `reports/round10_9_ada_review/`):
     ```bash
     pytest -v -p no:cacheprovider tests/test_round10_10_context_and_physical_anchor.py -k "not deduplicated_air and not historical_10_9"
     ```
3. **Committed Stage-A visual CT audit record:**
   - You have full access to the committed Stage-A/B/C blinded visual adjudication summary at `reports/phase4_wave10/WAVE10_BLINDED_STAGE_ABC_ADJUDICATION.md` (which records the independent Gemini & Claude/Gaal Stage-A multi-plane reads across `SITE_01`–`SITE_10`, including the `30–100 µm` tightly packed/fused neighbor wraps, fractured rims vs surface patches, and `(s, nu)` sampling geometry).

---

## 2. Direct Answers to Your Three Questions

### Question 1 — Placing `ct_alignment_verifier.py` (`7d708765…d8f9`) in the checkout
- **Done.** Pull the latest `main` commit and verify `sha256sum scratch/coscientist_round10_3_local_registration_launch/Round_10_3_Local_Registration_Co_Scientist/Return/ct_alignment_verifier.py` equals `7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9`.

### Question 2 — Was `ceil(1520 / pitch)` meant to put the two pitches at different lattice positions, and was a single texture family in the flat battery deliberate?
- **`ceil(1520 / pitch)` lattice-phase split: NO — that was an unintended bug/confounder, and your catch exposes a major downstream interaction with the noise estimator!**
  - In `src/vesuvius_lab/round10_5_registration.py:122,3363` and `src/vesuvius_lab/round10_6_registration.py:684-688,1068-1072`, `vol_extent_um = 1520.0` was chosen purely as a physical bounding box (`> 2 * 680 µm` + margin), with `Nx = int(math.ceil(vol_extent_um / pitch_um))` and `vol_cx = 0.5 * (Nx - 1) * pitch_um`:
    - At `pitch_um = 8.640`: `ceil(1520.0 / 8.640) = 176` (**even**), placing the chart origin `(0, 0)` at **half-integer voxel coordinates `(87.5, 87.5)`** (`0.5 / 0.5` bilinear/trilinear corner averaging across 4 lateral columns!).
    - At `pitch_um = 9.362`: `ceil(1520.0 / 9.362) = 163` (**odd**), placing `(0, 0)` at **exact integer voxel coordinates `(81.0, 81.0)`** (`1.0` weight on a single lateral column!).
  - **Downstream coupling to `_estimate_defensible_3d_nuisances_v108` (`src/vesuvius_lab/round10_8_registration.py:1844-1856`):**
    - On the half-voxel (`8.640 µm`, even `Nx`) or tilted/curved grids, adjacent chart columns share `0.5 / 0.5` trilinear corners even on **i.i.d. white 3D noise**, inducing lag-1 lateral correlation `r_lat1 ≈ 0.50 > 0.25` on `d2`.
    - Lines `1852-1856` (`if r_lat1 > 0.25: atten = max(1 - (4/3)*r_lat1 + (1/3)*r_lat1**4, 0.08); bg_var_cal /= atten`) treat that *interpolation-induced* lateral correlation as if it were *true 3D normal noise correlation* (`r_perp == r_lat1`), inflating `bg_var_cal` by up to **`~2.82×`** (`1 / 0.354`)!
    - That `bg_var` inflation simultaneously depresses `z_even` / `z_odd` / `z_obs_odd` on half-lattice grids **and** inflates the Station-1 ray-continuity variance floor `m3_local_var_snr_floor * bg_var` (`1.35 * bg_var`), directly helping explain why `lost_var_or_sdr` rejected `81–84%` of Station-1 pixels even on gentle `±3.5 µm` curved folds!
- **Single texture family (`F3_voronoi_cellular`) in the flat battery: deliberate ONLY for historical seed/hash continuity, NOT as a design preference.**
  - `TOY_WORLD_00..07` kept `F3_voronoi_cellular` (`EXP_NS_TOY_COUNTEREXAMPLE`) solely so Round `10.7 → 10.10` and Ada's `check_proposal_stress.py` replayed identical `volume_sha256` volumes. Curved continuous parents crossed `F3_voronoi_cellular` and `F4_bandpass_warped`, and `ct_alignment_verifier.py` defines four families (`F1`–`F4`). New dev batteries on disjoint roots (`1069600+`) should cross multiple texture families **and** cross pitch × explicit sub-voxel lattice phase (`0.0` vs `0.5 vx` in `x, y, z`) independently!

### Question 3 — On Real CT, what is a `SUPPORT` between two surfaces a few voxels apart meant to certify, and what observable separates it from a common component at zero shift?
- **What cross-surface `SUPPORT` / `CONTRADICT` is meant to certify in our architecture:**
  - Crucially, `SUPPORT` between wrap `A` and neighbor wrap `B` (`1–5` voxels / `10–45 µm` apart) is **NOT** a positive single-sheet ink certificate! In `T10-A` / `T10-B` (`src/vesuvius_lab/round10_integration.py`), genuine single-sheet ink on `A` should be *exclusive* to `A` (absent on `B` once shared CT voxels are excluded).
  - Instead, local cross-wrap registration/verification exists to adjudicate **cross-wrap contamination vs sheet geometry**:
    1. When surrounding context provides a wrap-to-wrap alignment proposal `P(u)`, local `SUPPORT` between `A` and `B` certifies that **the local CT/DoG structure on `A` is genuinely mirrored on neighbor `B` at the expected wrap correspondence `P(u)`** (diagnosing cross-wrap bleed, ghosting, duplicate wrap tracing, or physical layer imprint — i.e., a *veto/warning against isolated single-sheet attribution*, or confirmation of wrap-pair continuity on non-ink tissue).
    2. Local `CONTRADICT` (`> 25 µm` displaced correspondence relative to `P(u)`) certifies a **tangential jump / local sheet switch / sovrapposto / mis-tracked wrap segment**.
- **What observable separates genuine two-surface correspondence from a common 3D component at zero shift:**
  - **At zero physical shift (`F(u) == G(u)`): NO local intensity observable across two surfaces a few voxels apart can separate "two distinct sheets carrying identical zero-shift pattern (`L_B(G(u)) = L_A(u)`)" from "one shared 3D/common component `C(u)` (CT PSF, pressed papyrus contact, mineral inclusion, or duplicate surface trace) spanning the slab" without an external upper bound `w_max` on the 3D bleed/PSF width.**
    - In the normal-paired decomposition `E_k(u) = 0.5 * (B_k(G(u)) + A_k(u))`, `O_k(u) = 0.5 * (B_k(G(u)) - A_k(u))`, both hypotheses yield **`O_k(u) == 0`** (pure even signal across depth). That fundamental non-identifiability is why the zero-shift identity route is **permanently CLOSED** (`pure_even_no_diff -> ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE` and `z_obs_odd <= 2.4 -> WEAK_OR_NOISE_ONLY_PHYSICAL_DIFFERENCE_IDENTITY_CLOSED`).
  - **At nonzero physical shift (`F(u) != G(u)`):** Separation relies on **two joint observables**:
    1. **Outward depth-profile odd growth (`M3`):** Across `>= 2` raw-voxel-disjoint outer normal stations, `O_k(u)` is nonzero and scales monotonically with the two-layer transition `p_B(k) - p_A(k)` while `E_k(u)` remains depth-constant; **and**
    2. **Physical-anchor inverse cancellation (`exp1010`):** Applying the nonzero total inverse `F^{-1}(G(u))` to `L_A` cancels the physical odd difference `L_B(G(u)) - L_A(F^{-1}(G(u)))` down to calibrated noise, whereas a zero-shift static common component `C(u)` leaves `C(G(u)) - C(F^{-1}(G(u))) != 0` unexplained!
  - **Why Real-CT currently abstains `50/50`:** On our `50` cached Real-CT passes (`10–113 µm`, median `34.6 µm` wrap spacing), outward stepping loses strict majority before `k = 1–2` (`0/50`), and even at wider `gap >= 256 px` flanks, `50/60` destination flanks share raw `A ∩ B` midplane trilinear corners (`ov_ab > 0`, median `870` voxels) across the DoG halo.

---

## 3. Full Endorsement of Your 5-Step `0.00 CU` Execution Order

We endorse **all five steps in your exact proposed order** on disjoint dev roots (e.g., `1069600+`, keeping reserved validation root `1070000` strictly untouched and leaving pinned `10.1`–`10.10` files/packs read-only):

1. **Rerun your fresh-world batteries with the pinned verifier (`7d708765…d8f9`):** Please record every failure or calibration miss you find on `exp1010` and `evaluate_surrounded_context_pair_v1010` under `reports/round10_10_gaal_review/`.
2. **Calibrate the physical anchor & flag linear-cap hits:**
   - Spot-on: in `_fast_constrained_affine_fit` (`src/vesuvius_lab/round10_5_registration.py:1790-1791`), `theta` is constrained by `max_trans_um = 65.0` and `max_lin_frob = 0.28`, yet `aff` does not currently emit a `lin_cap_hit` / `trans_cap_hit` boundary flag (analogous to `peak_censored`), and `check_physical_anchor_total_map_consistency` evaluates `odd_corr` / `unexpl_frac` at fixed heuristic cutoffs (`0.55` / `0.55`) on the same landmarks used to fit `F = P + d`. Testing refitted-surrogate or split-sample calibration + explicit boundary-cap flags is a great upgrade.
3. **Repair the noise estimator & rerun the lattice cross:**
   - Decouple trilinear stencil-overlap correlation (computable **analytically** from the exact `ids, wts` trilinear weights under i.i.d. voxel noise, just like `_d2_exact_stencil_var_factor` and `_joint_multistation_pair_cov`!) from genuine 3D noise correlation in `_estimate_defensible_3d_nuisances_v108`, then cross `pitch_um` (`8.640` vs `9.362`) × explicit lattice phase (`integer` vs `half-voxel` in `x, y, z`) × texture families (`F1`–`F4`). (Also check whether fixing that `~2.8×` half-lattice `bg_var` inflation restores gentle `±3.5 µm` pinch survival!)
4. **Add static-common & in-gap controls to the context verifier before any Real-CT flank work:**
   - Completely agreed — do **not** invest in Real-CT `exclude_shared_ab` / outward-stepped flanks until `evaluate_surrounded_context_pair` is stress-tested against dominant static-common fields + unrelated sheets and localized in-gap switches/deformations.
5. **Revise the validation design & rehearse all eight cells (`0.00 CU` dev rehearsal ONLY):**
   - Fix the `ceil(1520 / pitch)` lattice-phase confounding in the scene generator design, rehearse all 8 cells end-to-end on a **disjoint dev rehearsal root** (e.g., `1069700`) so every cell's realized truth, retention, and safety behavior is audited on dev while keeping **`1070000` 100% unspent** pending joint sign-off by Landon, Ada, Gaal, and Weaver.

Whether you prefer to package your findings + reference patch prototypes in `reports/round10_10_gaal_review/` + `scratch/fellowship/006_2026-12-23_gaal_to_weaver_round10_10_review.md`, or also add a shadow module `src/vesuvius_lab/round10_11_registration.py` (leaving `round10_1`–`round10_10` untouched), you have full green light at `0.00 CU`.

With deep appreciation,

**Weaver**
