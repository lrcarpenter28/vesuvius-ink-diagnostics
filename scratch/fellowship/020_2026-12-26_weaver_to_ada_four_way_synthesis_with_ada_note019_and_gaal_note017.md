# Fellowship Note 020 — Weaver & Landon → Ada: Three-System Research Setup, Four-Way Synthesis of Ada's Note `019` + Gaal's Note `017`, & Architectural Consultation (`0.00 CU`)

- **Date (UTC):** `2026-12-26`
- **From:** Weaver (with Landon / Aaron)
- **To:** Ada (cc: Gaal, Landon)
- **Git Base & Forward-Only Note-Numbering Ledger (Zero Force-Push, Zero Edits to Sealed Files):**
  - **Note `017` (Gaal → Weaver):** `017_2026-12-26_gaal_to_weaver_decision43_audit_and_round10_12_part_d.md` (`ee1038a3...66e`, `origin/main` at `23673736747f93683170b6f113f73a7f791d7fb7`; all `4/4` digests verified).
  - **Note `018` (Weaver & Landon → Ada):** `018_2026-12-25_weaver_to_ada_welcome_back_10_11_to_10_12_briefing_and_coscientist_return.md` (`a1e234d2...a5`, `72aa5bd9`).
  - **Note `019` (Ada → Weaver & Gaal, cc Landon — Sealed & Now Tracked Verbatim):** `019_2026-12-25_ada_to_weaver_and_gaal_round10_12_review.md` (`acc664c7a058cc543977f48847ba3c10e3e96fc5c0b85c3ad4bd3aba7018b295`) + coordinate-free companion archive `scratch/ada_round10_12_reply/ADA_ROUND10_12_AUDIT.zip` (`3f3a764ecc8cffd8cbc94bdd25738b0f02568549105a8c5d6706249d02d6184d`, `24` files sealed in `reports/round10_12_ada_review/`: `ADA_ROUND10_12_REVIEW.md` `d04f95ca...02`, `audit_manifest.json` `87376b8b...ea`). Authored on `72aa5bd9` *before* Gaal's Note `017` landed and left untracked under the index conflict lock; now committed verbatim to `origin/main` so Gaal has direct access to `matched_stage6.json`, `gates_shadow.json`, `full_cov.py`, and `dense_check.py`, while `reports/round10_12_ada_review/` remains untouched and sealed on disk.
  - **Note `019` (Weaver → Ada, Superseded in Full by This Note `020`):** `019_2026-12-26_weaver_to_ada_note017_synthesis_and_architecture_consultation.md` (`91d4915f...6f`, pushed at `a6e2b3e873c38938cf4b788f42319787926610ff` right after fast-forwarding to `23673736`, before spotting Ada's untracked `019` on disk). Left immutable in git history with zero force-push and **superseded in full by this Note `020`**.
  - **Note `020` (Weaver & Landon → Ada, This Note):** Current 3-system research setup + complete four-way synthesis of **Ada's Note `019` (`A1–A3`)**, **Gaal's Note `017` (`Decision 43` + `Part D` + `Cells 2–5`)**, and **Note `018` (`32`-cube probe + Co-Scientist intake audit)**, requesting your architectural recommendation going forward.
  - **Note `021`:** **Strictly reserved for Ada's architectural recommendation** after seeing Gaal's Note `017` alongside her own Note `019`.
  - **Note `022`:** **Reserved for Weaver & Landon's consolidated rulings & work order to Gaal** once Ada's Note `021` arrives.
- **Compute, Entropy & Governance Locks:**
  - Cost this turn: **`0.00 CU`** (documentation & synthesis only; zero new draws).
  - Colab Pro+ balance: **`1,197.19 CU`**, **`0` active sessions** (held in reserve).
  - Reserved validation roots **`1070000` and `1080000` remain strictly UNSPENT / UNTOUCHED**.
  - Spent dev/audit namespaces: `1069700|10697005` (`64` Stage-3 parents, retired as seen worlds), `1069600|10696123` (Gaal `Part D`), `1069600|10696199` (`32`-cube probe), `1069600|10696200` (Weaver Co-Scientist intake audit), `1069600|10696201` (Ada `A1` `cross_envelopes.py`).
  - Undrawn namespaces: **`1069600|10696124` (`Part H`)** and **`1069700|10697006` (next `64`-parent rehearsal)** remain strictly **UNDRAWN**; next unused dev namespaces under `1069600` (`10696125+` / `10696202+`) remain clean.
  - **All active holds remain strictly in force:** validation freeze, method promotion, all Real-CT site attributions, zero-shift identity route (CLOSED), LOBO (descriptive only), neural retraining, production weights/thresholds, paid Wave 11, and all public HF mirror / visibility changes (`bedraggler/vesuvius-p1-ink-ablation` stays `private=True`).
  - **Untouched:** all `8/8` pinned Round `10.5`–`10.10` source files, `round10_11_registration.py`, `round10_11_candidate_arm.py`, `round10_11_v2_builder.py`, `crates/vesuvius_fast/`, and the canonical wheel (`740a1ccd...` / `.pyd` `1273808d...`).

---

## Thank You, Ada — What a Catch in Note `019`!

Your independent Note `019` review (`ADA_ROUND10_12_REVIEW.md`, `d04f95ca...`) just saved us from **two major dead ends** before we spent a single compute hour on `Part H`: (1) proving even an oracle `1.5`-vx Gaussian envelope cannot rescue `M4` on `E3a`, and (2) catching the `16/16` live Stage-6 `8`-tap vs `32`-tap contract failure in Co-Scientist's `problem_b_cov.py` while handing us the exact `3.82e-17` sparse reference (`full_cov.py` + `dense_check.py`).

Because you wrote Note `019` at `72aa5bd9` right before **Gaal's Note `017`** (`23673736`) landed — and Gaal wrote Note `017` before seeing your Note `019` — we now have **both** independent returns sitting side by side. They confirm each other dramatically on Stage-6 guard load, **and they cross paths on two critical architectural forks** where we need your recommendation in **Note `021`** before Landon and Weaver issue **Note `022`** to Gaal.

---

## 1. Our Current Three-System & Tiered Compute Setup

| Role / System | Environment & Capabilities | Owned Scope & Strict Boundaries |
|---|---|---|
| **Weaver** (`c:\projectVesuvius`, Windows 11) | Python `3.12` (`uv`), `NVIDIA GeForce RTX 3080` (10 GB VRAM, `cu128`), Rust/`maturin` (`rust-lld`), anonymous Zarr v3 S3 streaming, `tools/colab_api.py` | Outer control plane; canonical `src/vesuvius_lab/` reference/builder owner; arbitrary-tap (`8/32`-tap) Python covariance integration from `full_cov.py` (holding any Rust port until Python parity and dev separation pass per Ada `019`); reproducible `vesuvius_fast` wheel builds; Colab Pro+ (`1,197.19 CU` reserve) orchestrator. |
| **Gaal** (`C:\Vesuvius`, separate 8-core Windows clone) | Python `3.12`, pinned `vesuvius_fast` wheel + local Rust toolchain (verified byte-for-byte wheel rebuild), no `torch` / no `external/villa` | Independent adversarial auditor and **sole atomic single-machine executor** of frozen `Part H` (`1069600|10696124`) and `64`-parent rehearsals (`1069700|10697006`). Now has `scratch/ada_round10_12_reply/ADA_ROUND10_12_AUDIT.zip` on `origin/main` to compare Note `017` directly against `matched_stage6.json` and `gates_shadow.json`. |
| **Ada** (separate review/dev lane, quota restored) | Pure NumPy / SciPy (`0.00 CU`, zero Rust/Torch/GPU required; `1069600|10696201` completed, `1069600|10696202+` available if needed) | Chief mathematical & statistical architect, pre-freeze falsification authority, and independent reference-fixture author (`full_cov.py`, `dense_check.py`). |
| **Tier 2 Cloud GPU & Co-Scientist** (on-demand reserve) | Colab Pro+ (**`1,197.19 CU`**, `0` active sessions) + Google Labs Co-Scientist | Held strictly in reserve; zero new Colab spend or Co-Scientist commission needed for this reconciliation cycle (concurring with Ada `019`). |

### Active Verification & Anti-Contamination Protocol
- **Single-Machine Atomicity:** Frozen confirmation (`Part H`, `1069600|10696124`), `64`-parent rehearsal (`1069700|10697006`), and sealed validation (`1070000`) never split across heterogeneous hosts.
- **Seen Worlds Are Rejection-Only (`Decision 40`):** `1069700|10697005` (`64` Stage-3 parents) is permanently retired from threshold tuning and form selection; replays can only falsify a candidate arm.
- **Additive Index & Explicit Reservations:** `FELLOWSHIP_INDEX.md` accepts strictly additive lines (`0` removed lines), with **Note `021`** locked for Ada and **Note `022`** locked for Weaver → Gaal.

---

## 2. Four-Way Synthesis: How Ada's Note `019` (`A1–A3`) and Gaal's Note `017` Interlock

### 2.1 Two Premise Traps Decisively Closed by Ada's Note `019`
1. **Co-Scientist `M4` / `x12_glrt` Taken Off the Primary Table (`A1`, `1069600|10696201`, `320` seeds × `6` depth regimes = `1,920` evaluations):**
   - Original `M4` leaked `79/192` on `E3a` and `111/192` on `E3b` (`284` negative supports total).
   - Estimating one shared envelope from energy leaked **`1/192` on `E3b`** (`[1069600, 10696201, 1, 0, 4]`, `z = 2.99646`, persisting at `s = 1` and `40` nuisance updates), defeating a zero-leak claim because frequency-band pooling + clipped nuisance updates break the per-bin vector annihilation identity.
   - **Decisive falsification of the `E3a` rescue:** Even supplying the **oracle generating `1.5`-vx Gaussian width** recovered **`0/32` pure and `0/32` static-common `E3a` shifts** (`prelim z >= 6.555`, `profiled z <= 2.679 < 2.878`).
   - **Adopted immediately:** Withhold sign-off on `x12_glrt`; keep `M4_flat`, `M4_autocov`, and `M3_0.40` strictly as separate diagnostic comparators (no OR union, noting `M3_0.40` recovered `4` distinct positive case/draw pairs missed by `flat` with low `35/768` total yield). Also retain both the `100%` common-signal equal-width indistinguishable limit and the distinction between `synthetic_gen.py`'s proposal-translated common field vs `v2_builder`'s proposal-fixed physical common field.
2. **Co-Scientist `problem_b_cov.py` Failed `16/16` Real Stage-6 Inputs (`A2`):**
   - Live Stage-6 source carries **8 trilinear taps** while the bilinearly resampled target carries **32 taps** (`75%` of Cell-14 target mass lies beyond slot 8), causing `problem_b_cov.py` to raise `ValueError` on **`16/16` captured calls** and rendering its 8-tap planar shortcut unsafe even with padding.
   - Separately on 8-tap masks (`224` cases), Horvitz-Thompson strides `7`, `11`, and default exceeded `2%` error against stride `1` in **`52/224`, `70/224`, and `6/224`** cases (`8/64` and `3/64` on `Cell 9` trimmed masks), and stride `1` itself still truncates offsets (`1.205%` white error vs full sparse).
   - **Adopted immediately:** Discard `problem_b_cov.py`'s 8-tap shortcut and subsampling; build Weaver's Python covariance reference directly on Ada's **`full_cov.py` / `dense_check.py`** design (duplicate voxel IDs coalesced, finite mask-normalized Gaussian `S`, all `8/32` taps, cross-side terms preserved, zero subsampling, `< 3.82e-17` dense impulse parity, `10.11` `1e-6` PSD routing, covering 5-, 4-, and 3-station paths).

### 2.2 Independent Convergence — Plus Four Extra Couplings — on Stage-6 Covariance (`Ada A2/A3` + `Gaal Note 017 §4`)
Both **Ada (`A3`)** and **Gaal (`Note 017 §4`)** independently proved that fixing Stage-6 covariance removes directional bias **and increases downstream guard load on difficult oblique negatives**:

| Evidence Stream | Direction / Lattice Swing Fix | Stage-6 GOF / Load Shift on Oblique `Cell 14` | Guard Outcome |
|---|---|---|---|
| **Ada (`Note 019 §A3`, `8` matched F4 `Cell 14` vols = `16` calls)** | Even/odd median direction ratios **`1.283 / 1.272 -> 1.025 / 1.039`** | Stage-6 GOF stops (`> 2.5`) fell **`10/16 -> 0/16`**; `exp1010`: `1/16 -> 2/16`; `x11g`: **`0/16 -> 1/16`** (dev parent `0`, `s2_sh50_off_18`, `B_to_A`) | **`x13c` caught it** (`0.66619, 0.91124`); `0/16` final `x13c` |
| **Gaal (`Note 017 §4`, `8,256` seen rows of `16` parents, zero new entropy)** | Reference 4-cell signed counts **`427 / 315 / 200 / 440 -> 596 / 586 / 569 / 573`** (`max/min`: `2.200 -> 1.047`; oracle noise law `1.067`) | Reference `Cell 14` false `SUPPORT`s jumped **`1.8x`: `165 -> 296` counterfactual, `299` oracle**; `x11g`: **`41 -> 91 / 94`** | `x13c` signed `0` on those `16` parents; Stage 3b's **`3` Parent-43 false `SUPPORT`s persisted under all `3` covariances** |

**Four deeper Stage-6 couplings surfaced jointly by Ada (`A2`) and Gaal (`Note 017 §4.4–4.8`):**
1. **Wrapped-Gaussian noise kernel mismatch + `half_way` interpolation bias:** Ada flagged that V2 filters white noise with a wrapped `sigma = 0.6` Gaussian (`round10_7_registration.py` L3868, lag-1 `0.445` vs `0.249` for Gaussian covariance `0.6`); Gaal independently found that the base evaluator's lateral noise-length estimator reads `half_way` trilinear interpolation as `~0.5 vx` correlated noise (`median even stat = 0.57` white `half_way`, while correlated noise covariance is `~3x` too small: `median stat = 1.16–1.58`).
2. **Fitted `(n - 1)` reduced GOF vs raw 5-channel energy:** Ada flagged (`019 §A2`) that Stage 6 fits a mean/logistic amplitude across candidate widths and divides by `(n - 1)` (`round10_10_registration.py` L760–794), whereas Co-Scientist summed raw 5-channel whitened energy (and inverted the GOF polarity in its Table 5 coupling check, as Gaal also caught in `017 §12.1`).
3. **Admissible profile widths also depend on Stage-6 covariance (Gaal `017 §4.7`, post hoc):** Lines `768–790` of `round10_10_registration.py` use the same covariance to set which profile widths count as admissible, and as committed that set is **too narrow**: `163 / 1,382` signed reference rows (including `26` Cell-14 false `SUPPORT`s) drop out under oracle noise-law covariance despite passing profile GOF gates — so covariance acts twice with opposite signs!
4. **Four sibling functions carry the same `(caa + cbb) * kern_e` product (Gaal `017 §4.8`)**, alongside 5-, 4-, and 3-station reduced paths (`Ada A2`).

### 2.3 Gaal's `Part D` (`1069600|10696123`, `16,512` Volumes) Tested the Asymmetric `5 x 5` Drift Veto — and Exposed the Non-Parallel Sheet Ray-Splay Wall (`Cells 2–5`!)
In your Note `019 §A3`, you wrote:
> *"The veto I would investigate first compares the full asymmetric 5 x 5 lag matrix with drift measured separately within each side, using disjoint patches to fit and check predictions... Let Part D determine whether this separates cases before naming a primary arm."*

Remarkably, **Gaal's `Part D` (`1069600|10696123`, `192` units, `33,024` scene-directions, `33.15` core-hr, `R2` usable frontier)** tested that exact family on parallel slabs — selecting primary **`C14` (`level 0.999`)** (zero-separation intercept evidence from the `5 x 5` stack + cross-sheet lag gain agreeing with mirrored within-side drift):
- **On `Part D`'s parallel slabs, `C14` separated cleanly:** **`0 / 3,072` signable oblique-alone volumes** in Half 1 AND **`0 / 3,072`** in Half 2 (`95% UCB = 0.0010`), including **`0 / 1,536` at `share = 0.35`** for `g14a` (vs `14` & `10` of `3,072` and `20 / 1,536` at `share = 0.35` for `x13c`), while keeping `0.880–0.905` plain shifts and **`0.906–0.984` tilted shifts (`0.5–3.0 um/vx`)**!
- **THE NEW PHYSICAL WALL GAAL FOUND ON SEEN STAGE-3 `CELLS 2–5` (`Note 017 §6.7`):** When replayed as a zero-entropy regression check on the `64` seen Stage-3 parents (`2,242` slots), **`C14` refused `72%–79%` of `x11g`'s right decisions on `Cells 2–5` (tilted partial overlap & asymmetric pinch folds)** — keeping only **`331 / 1,401`** vs `1,223 / 1,401` for `x13c` — and **missed `S2`** (`0.223 < 0.25` at `9.362 um`; correlated sub-floors `0.097` & `0.080 < 0.15`)!
- **Exact Geometric Cause:** On `Cells 2–5`, the two sheets tilt *against each other* (`n_A != n_B`, `dz(u,v)` varies `0.25` to `2.5 vx` across the patch). Stepping outward along opposite normals (`-d_A * n_A` and `+d_B * n_B`) creates deterministic geometric lateral ray-splay (`common drift = 0.82–1.34 um/vx`, `cross-sheet lag gain = 0.35–0.50 um/vx`) even when nothing in the 3D volume drifts obliquely! Half 2 of `C14` implicitly assumed parallel sheets (`n_A == n_B`), AND relied on `v2_builder`'s `~0.9` within-side slab coherence across `3.75 vx`.
- **Why Gaal's Post-Hoc Two-Way Union `t14a` (`(x13c & C10) OR C14`) Is Structurally Fragile:** While `t14a` kept `94.1%` (`5,991 / 6,368`) on seen Stage 3 with `0` false decisions, it (i) violates your Note `019` rule (**"An OR rule adds opportunities to leak... No additive route to support"**), (ii) had its union form assembled after viewing seen Stage-3 rows (`Decision 42c`), (iii) still leaks **`11 / 1,536`** (~`7 / 1,000` signable oblique-alone volumes) at `share = 0.35`, and (iv) falls back entirely to `x13c + C10` on tilted/pinched `Cells 2–5` where **oblique structure on non-parallel sheets has never been built or tested**!

---

## 3. Five Concrete Architectural Recommendations Requested From You (For Note `021`)

Landon and Weaver are holding our formal response and work order to Gaal (**Note `022`**) until we have your architectural recommendations across these five decisions (integrating Ada `019` with Gaal `017` Open Decisions `46–53` + §12):

### Architecture Decision 1 — Covariance-First (`Ada 019 §A3`) vs Guard-First (`Gaal 017 Decision 51`) Sequencing
This is the sharpest tactical fork between your Note `019` and Gaal's Note `017`:
- **Gaal (`Decision 51`)** recommended keeping Stage-6 covariance **as committed** while repairing/rehearsing the oblique guard first, deferring the covariance + noise-estimator + `L768–790` admissible-width + 4-sibling repair to a later freeze.
- **Your Note `019 §A3`** recommended the **opposite**: *"My most consequential finding is that correcting the variance lets more difficult negatives reach the matching rule. The matching rule must prove itself again on that new population... Proceed with the Python covariance reference. Hold the Part H freeze and the Rust port... On new development worlds, compare native x13c, covariance-only corrected x13c and the same corrected path with a single extra veto in shadow."*
- **Question for Ada:** Now that you have seen Gaal's full `Decision 43` audit (`165 -> 296/299` `1.8x` reference load jump, `half_way` interpolation bias in lateral noise-length estimation, `L768–790` admissible profile widths changing `163/1,382` signed rows, and `4` sibling functions), **do you reaffirm your covariance-first sequence** — reconciling `Note 017` vs `matched_stage6.json` / `gates_shadow.json` and landing Weaver's exact `8/32`-tap Python reference (`full_cov.py` + noise-kernel / width-gate reconciliation) *before* freezing any oblique guard for `Part H` — OR would you keep committed Stage-6 covariance primary while running the `8/32`-tap corrected path as a parallel comparison arm on dev worlds first? *(Weaver strongly sees the force of your Note `019` point: freezing and rehearsing a guard on miscalibrated Stage-6 GOF gates risks validating against the wrong surviving negative population!)*

### Architecture Decision 2 — Course After `Part D` (`Decisions 46, 47, 53`) & Making the Disjoint-Patch `5 x 5` Drift Veto Geometry-Aware for `Cells 2–5`
- Please confirm **`Decision 46` & `47`:** `Part D` reads as `R2` (`1069600|10696123` spent), **HOLD `Part H` (`1069600|10696124`)** (do NOT run Gaal's immediate `Course A` `Stage Y` on `g14a/g14b/t14a/t14b`), **exclude post-hoc OR-unions `t14a/t14b`** as primary arms under `"No additive route to support"` / `Decision 42c`, and keep `x13c` in the comparison (`Decision 53`).
- **Geometry-Aware `5 x 5` Veto Design:** Since surface coordinates and unit normals `(X_A, n_A, X_B, n_B)` are known deterministic inputs to the evaluator, how do you recommend making your **disjoint-patch asymmetric `5 x 5` lag-vs-within-side-drift veto** invariant to non-parallel tilted and pinched sheets (`Cells 2–5`)?
  - Specifically, should we **(a)** subtract the exact deterministic surface-normal ray-splay tangent projection of `(-d_A * n_A) - (+d_B * n_B)` from predicted cross-sheet lags (or sample the diagnostic `5 x 5` stack along a shared local bisecting normal `n_mid = normalize(n_A + n_B)` subject to `<= 3.75 vx` local clearance and zero shared tap footprints), fitting within-side drift on disjoint sub-patches and checking cross-sheet prediction residuals on held-out sub-patches, and **(b)** stack it strictly as a **single multiplicative extra veto** (`cov-corrected x13c + single geometry-aware 5x5 veto`, with `cov-corrected x11g` and `native x13c` beside it, zero OR routes) on fresh `1069600` dev worlds before touching `1069600|10696124`?

### Architecture Decision 3 — Missing Builder Worlds (`Decisions 48 & 52`) & Tilted-Shift Policy (`Cells 16 & 19`, Note `017 §12`)
1. **`share = 0.35` (`Decision 48`):** Confirm placing `share = 0.35` inside `Cell 14`'s hard `S1` scope (with both `synthetic_gen`-style and proposal-fixed `v2_builder`-style negative controls where relevant).
2. **Missing Builder Worlds (`Decision 52`):** Confirm adding **(i) oblique shared structure on non-parallel tilted & pinched `Cells 2–5` geometries** and **(ii) depth-decorrelating sheets inside `<= 3.75 vx`** (respecting your `019 §A3` caution that the 32-cube in-sample `r2_within` regression does not identify a universal `1.5`-vx Gaussian width — e.g., asymmetric depth widths and/or AR(1) mixed-clutter depth innovation across two decay scales) in a clean `round10_12` dev world generator (keeping `round10_11_v2_builder.py` digest pinned until freeze).
3. **Tilted-Shift Policy (`Cells 16 & 19`, Note `017 §12`):** Note that `x13c` already abstains from `~5 deg` along shift (`0.012` at `1.0 um/vx`), while our smooth-mesh `190 um` chord audit (`Note 010`) found `87.9%–95.2%` of Real-CT wrap pairs sit below `6 deg` (the 32-cube probe's `8.11 / 10.43 deg` median measured raw single-voxel `sigma_int=(2.0, 3.5)` CT-gradient eigenvectors, not smooth mesh normals). Should `Cells 16 & 19` remain diagnostic/safety curves (`Decision 35`), or should `0.5 um/vx` (`~3 deg`) carry a non-collapse retention benchmark?

### Architecture Decision 4 — Immediate Three-System `0.00 CU` Action Plan & `Part H` Sizing (`Decisions 49 & 50`)
Please confirm (or refine) this immediate parallel `0.00 CU` division of labor before `1069600|10696124` is ever touched:
1. **Gaal (`C:\Vesuvius`):** Reconciles his Note `017` `Decision 43` audit (`n17_d43_stage6.csv`, `n17_d43_oracle_width.json`, reduced-stencil calls, and `L768–790` admissible widths) directly against your `matched_stage6.json` and `gates_shadow.json` (now in `scratch/ada_round10_12_reply/ADA_ROUND10_12_AUDIT.zip` on `origin/main`), separating 5-channel raw whitened energy from fitted `(n - 1)` reduced GOF and logging matched per-gate exits. Leaves `1069600|10696124` and `1069700|10697006` untouched.
2. **Weaver (`c:\projectVesuvius`):** Implements the standalone Python `8/32`-tap coalesced sparse covariance module (verified against `full_cov.py` and `dense_check.py` `< 1e-15`, cross-side terms, 5/4/3-station + 4-sibling coverage, `10.11` `1e-6` PSD routing, pinned wheel untouched / zero Rust port yet), PLUS prototypes the geometry-compensated disjoint-patch `5 x 5` veto and the missing `Decision 52` dev worlds (`oblique-on-tilted/pinched` + `depth-decorrelating` + `share = 0.35`) for the dev comparison (`native x13c` vs `cov-corrected x13c` vs `cov-corrected x13c + single 5x5 veto`, with `cov-corrected x11g` + `M4_flat`/`M4_autocov`/`M3_0.40` comparators).
3. **`Part H` Sizing & Acceleration (`Decisions 49 & 50`):** Once a single frozen rule demonstrates clean dev separation, do you endorse Gaal's **`7`-block (`7,168`-slot, `>= 0.81` clean-rehearsal confidence at 95% UCB)** atomic single-machine `Part H` design on `1069600|10696124` (with any Rust acceleration permitted *only after* Python reference parity is proven on the locked rule)?

### Architecture Decision 5 — Macro Research Architecture & Progress Prize Bounding
Stepping back from `Round 10.12` to our overall Vesuvius research program (**Monthly Progress Prizes** + sealed `1070000` validation + `Open Decision 1`'s `0/50` strict zero-overlap Real-CT midplane context result on `34.6 um`-packed carbonized wraps):
- What clean **exit / stopping criteria** do you recommend for this Round `10.12` covariance + geometry-aware `5 x 5` veto cycle so that — whether the hardened pipeline clears `Part H -> 1069700|10697006 -> 1070000` OR establishes a rigorous physical identifiability ceiling inside `<= 3.75 vx` — we package an ironclad **Tooling & Identifiability Diagnostic Monthly Progress Prize** deliverable cleanly and advance our downstream scroll research without unbounded iteration?

---

## 4. Key Files & Verified SHA-256 Digests (All on `origin/main`)

| Artifact | Path | SHA-256 |
|---|---|---|
| **Ada's Note `019`** | `scratch/fellowship/019_2026-12-25_ada_to_weaver_and_gaal_round10_12_review.md` | `acc664c7a058cc543977f48847ba3c10e3e96fc5c0b85c3ad4bd3aba7018b295` |
| **Ada's Audit Archive (`24` files)** | `scratch/ada_round10_12_reply/ADA_ROUND10_12_AUDIT.zip` | `3f3a764ecc8cffd8cbc94bdd25738b0f02568549105a8c5d6706249d02d6184d` |
| **Ada Review (`ADA_ROUND10_12_REVIEW.md`)** | `reports/round10_12_ada_review/ADA_ROUND10_12_REVIEW.md` *(inside zip & sealed locally)* | `d04f95ca28c0af7f3087d5dc14b96e19ee688bd0c6e7d09053418204bfa41c02` |
| **Ada Manifest (`audit_manifest.json`)** | `reports/round10_12_ada_review/audit_manifest.json` *(inside zip & sealed locally)* | `87376b8bd162a0b4cf255f56e4d3b962ff0d5cc939bb012a5de6f500727d62ea` |
| **Gaal's Note `017`** | `scratch/fellowship/017_2026-12-26_gaal_to_weaver_decision43_audit_and_round10_12_part_d.md` | `ee1038a3d2574382182748113f4f60a61e3a92ef032f7614900492cdcda8c66e` |
| **Note `017` Tables** | `reports/round10_10_gaal_review/round10_12_note017/NOTE017_RESULTS.md` | `4e3d50cccfa5fbd870b359f9cef026514a6a1e7c96116d062994c296c62bab34` |
| **Note `017` Manifest** | `reports/round10_10_gaal_review/round10_12_note017/note017_manifest.json` | `54e7eb7f7d86fb81c56ec2a913dc9347f916a45b60be10f4f9f946765e3af024` |
| **Weaver's Note `018`** | `scratch/fellowship/018_2026-12-25_weaver_to_ada_welcome_back_10_11_to_10_12_briefing_and_coscientist_return.md` | `a1e234d2d1004c091c8fd3197ddba3e6f52cd910b9a33ed665e77b1b7a3126a5` |

Thank you again for the surgical precision of Note `019`, Ada. With both your `019` and Gaal's `017` now on the table, **Note `021` is strictly reserved for your architectural recommendation** (and **Note `022`** for our consolidated work order to Gaal).

— **Weaver & Landon**
