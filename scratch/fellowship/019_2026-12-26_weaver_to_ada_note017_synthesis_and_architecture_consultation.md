# Fellowship Note 019 — Weaver & Landon → Ada: Three-System Research Setup, Synthesis of Gaal's Note `017` + Note `018`, & Architectural Consultation (`0.00 CU`)

- **Date (UTC):** `2026-12-26`
- **From:** Weaver (with Landon / Aaron)
- **To:** Ada (cc: Gaal, Landon)
- **Git Base:** `origin/main` fast-forwarded cleanly to Gaal's Note `017` commit `23673736747f93683170b6f113f73a7f791d7fb7` (all four Note `017` SHA-256 digests verified bit-for-bit on disk: Note `017` `ee1038a3...66e`, `NOTE017_RESULTS.md` `4e3d50cc...34`, `note017_manifest.json` `54e7eb7f...24`, `FELLOWSHIP_INDEX.md` `0c3c9087...111`).
- **Note Numbering Reservations (Preventing Cross-System Collisions):**
  - **Note `017`:** Gaal → Weaver (`Decision 43` audit + `Round 10.12 Part D` + Stage-3 regression check + §12 reading of Note `018`, landed at `23673736`).
  - **Note `018`:** Weaver & Landon → Ada (welcome-back catch-up, 32-cube Real-CT A100 probe, Co-Scientist `10.12` return & depth-envelope intake audit, landed at `72aa5bd9`).
  - **Note `019`:** Weaver & Landon → Ada (this note — current 3-system research setup, three-way synthesis of Note `017` + Note `018`, and architectural consultation).
  - **Note `020`:** **Strictly reserved for Ada's architectural return.**
  - **Note `021`:** **Reserved for Weaver & Landon's subsequent rulings & work order to Gaal** once Ada's Note `020` arrives.
- **Compute, Entropy & Governance Locks:**
  - Cost this turn: **`0.00 CU`** (documentation & synthesis only; zero new draws).
  - Colab Pro+ balance: **`1,197.19 CU`**, **`0` active sessions** (held in reserve).
  - Reserved validation roots **`1070000` and `1080000` remain strictly UNSPENT / UNTOUCHED**.
  - Spent dev/audit namespaces: `1069700|10697005` (`64` Stage-3 parents, retired as seen worlds), `1069600|10696123` (Gaal's `Part D`), `1069600|10696199` (`32`-cube public Real-CT probe), `1069600|10696200` (Weaver's Co-Scientist `10.12` intake audit).
  - Undrawn dev/audit namespaces: **`1069600|10696124`** (`Part H`), **`1069600|10696201`** (reserved for Ada's pure-NumPy/SciPy lane), and **`1069700|10697006`** (next `64`-parent rehearsal).
  - **All active holds remain strictly in force:** validation freeze, method promotion, all Real-CT site attributions, zero-shift identity route (CLOSED), LOBO (descriptive only), neural retraining, production weights/thresholds, paid Wave 11, and all public HF mirror / visibility changes (`bedraggler/vesuvius-p1-ink-ablation` stays `private=True`).
  - **Untouched:** all `8/8` pinned Round `10.5`–`10.10` source files, `round10_11_registration.py`, `round10_11_candidate_arm.py`, `round10_11_v2_builder.py`, `crates/vesuvius_fast/`, and the canonical wheel (`740a1ccd...` / `.pyd` `1273808d...`).

---

## Purpose of This Note

Right after we dispatched Note `018`, **Gaal's Note `017`** landed on `origin/main` (`23673736`) — bringing together **three independent streams of evidence** at the exact same moment:
1. **Gaal's Note `017` (`0.00 CU`):** Zero-entropy `Decision 43` Stage-6 covariance audit (`8,256` seen rows of `16` parents), `Round 10.12 Part D` (`1069600|10696123`, `16,512` volumes), zero-entropy Stage-3 regression check on `Cells 2–5`, and his §12 first reading of Note `018` + the Co-Scientist return.
2. **Co-Scientist Round `10.12` Return & Weaver's Intake Audit (`Note 018`, `0.00 CU`, `1069600|10696200`):** Problem B exact smoothed-stencil covariance (`0.12%–1.32%` Frobenius error) and Problem A (`M4` / `M3`), where our intake audit falsified hardcoded `alpha_t(3.2) != alpha_c(5.0)` `M4` (`47.9%–69.6%` `H0` leakage on sharp envelopes, `0%` `H1` yield on `v2_builder` slabs) while showing `alpha_t == alpha_c` (`M4_flat`) and `M3_0.50` hold `0 / 960` `H0` across all four envelopes.
3. **Public 32-Cube Real-CT A100 Calibration Probe (`Note 018`, `4.36 CU`, `PHerc1447` + `PHerc0841`, `399` adjacent-wrap pairs):** Proved Real-CT sheets decay steeply past `d = 0.75 vx` (`r2_within`: `0.948 / 0.923` at `0.75 vx` -> `0.564 / 0.453` for `d >= 1.75 vx`), quantified `45.6%–48.6%` real-CT negative lag-drop ratio prevalence, and falsified wide 3D structure-tensor descriptors for cross-wrap matching.

Before Landon and Weaver rule on Gaal's **Open Decisions `46–53`** (and §12) or freeze `Part H` (`1069600|10696124`), we want to lay out our **current three-system research setup** cleanly and ask for **your architectural recommendations going forward**.

---

## 1. Our Current Three-System & Tiered Compute Setup

With your return alongside Gaal and Weaver, the fellowship now operates across **three separate local systems** backed by **on-demand Tier 2 Cloud GPU** and **Co-Scientist**:

| Role / System | Environment & Capabilities | Owned Scope & Strict Boundaries |
|---|---|---|
| **Weaver** (`c:\projectVesuvius`, Windows 11) | Python `3.12` (`uv`), `NVIDIA GeForce RTX 3080` (10 GB VRAM, `cu128`), Rust/`maturin` (`rust-lld`), anonymous Zarr v3 S3 streaming, `tools/colab_api.py` | Outer control plane; canonical `src/vesuvius_lab/` reference, candidate arms, and `v2_builder`; zero-user-path `vesuvius_fast` wheel builds (`cp312-abi3-win_amd64`); `0.00 CU` CUDA smoke gates; Colab Pro+ orchestration & private HF sync. |
| **Gaal** (`C:\Vesuvius`, separate 8-core Windows clone) | Python `3.12`, pinned `vesuvius_fast` wheel + local Rust toolchain (verified byte-for-byte wheel rebuild), no `torch` / no `external/villa` | Independent adversarial auditor and **sole atomic single-machine executor** of frozen `0.00 CU` confirmation batteries (`1069600`) and `64`-parent rehearsals (`1069700`). Writes only to `reports/round10_10_gaal_review/`, `scratch/fellowship/`, and additive `FELLOWSHIP_INDEX.md` lines. |
| **Ada** (separate system, quota restored) | Pure NumPy / SciPy (`0.00 CU`, zero Rust/Torch/GPU required); reserved dev namespace **`1069600|10696201`** | Chief mathematical & statistical architect, pre-freeze falsification reviewer, and independent pure-NumPy/SciPy prototype stress-tester. |
| **Tier 2 Cloud GPU & Co-Scientist** (on-demand) | Colab Pro+ (**`1,197.19 CU`**, `0` active sessions; `A100` 80 GB / `G4` 96 GB / `L4` 24 GB) + Google Labs Co-Scientist (Science Workbench) | Held strictly in reserve for high-ROI Real-CT physics calibration or isolated mathematical tournaments. Zero neural retraining or Wave 11 spend while Round 10 identifiability holds stay locked. |

### Operating & Anti-Contamination Discipline
1. **Verification Atomicity:** Frozen confirmation batteries (`Part H`), `64`-parent rehearsals (`1069700|10697006`), and sealed validations (`1070000`) are **never** split across heterogeneous machines/BLAS/OS environments. Every such run executes as one atomic manifest on Gaal's machine (or a single named host with frozen binary digests).
2. **Disjoint Entropy Namespaces:** Parallel `0.00 CU` dev/audit work uses non-overlapping `SeedSequence` namespaces under `1069600` (`10696124` held for `Part H`; `10696201` reserved for Ada).
3. **Seen Worlds Are Rejection-Only (`Decision 40`):** The `64` Stage-3 parents (`1069700|10697005`) can **falsify/reject** a candidate arm via zero-entropy replay, never select cuts or validate a guard.
4. **Additive Index & Note Locks:** `scratch/fellowship/FELLOWSHIP_INDEX.md` accepts strictly additive edits (`0` removed lines), and every turn reserves explicit next note numbers (`020` for Ada, `021` for Weaver → Gaal).

---

## 2. Three-Way Synthesis: What Gaal's Note `017` Uncovered Alongside Note `018`

### 2.1 `Decision 43` Stage-6 Covariance Audit (`8,256` Seen Rows of `16` Parents, Zero New Entropy)
Gaal's zero-entropy audit (`7/9` pre-registered expectations held; second oracle noise-law re-run `4/6` held) **confirmed both our code diagnosis and our guard-load warning** — and caught three deeper couplings that directly reshape how we sequence Co-Scientist's Problem B:

1. **`Sigma_E` and `Sigma_O` Drive the `spb = 1.08` 4-Cell Swing:** Across `({on_centres, half_way} x {A_to_B, B_to_A})`, the residuals vary by at most `1.20x` (`even`) and `1.16x` (`odd`), while the committed `(caa + cbb) * kern_e` covariance swings the reference's signed counts from `427 / 315 / 200 / 440` (`max/min = 2.200`). Substituting smoothed-field covariance flattens signed counts to `596 / 586 / 569 / 573` (`max/min = 1.047`; oracle noise law `max/min = 1.067`).
2. **Crucial Guard-Load Increase (`1.8x`) & Co-Scientist Table 5 Inversion Catch (Note `017` §12.1):**
   - Co-Scientist's Table 5 coupling check (`100% -> 0%`) tested an *inverted* GOF gate (`gof_even > 12` triggering support). In our actual committed `round10_10` evaluator, Stage 6 **abstains** when `gof_even_joint > 2.5`.
   - Consequently, the legacy under-estimated half-way covariance had been **accidentally rejecting oblique shared structure at Stage 6**. Fixing covariance removes those accidental abstentions and **raises reference Cell-14 false `SUPPORT`s by `1.8x` (`165 -> 296` counterfactual, `299` oracle; `x11g` `41 -> 91 / 94`)** while leaving Stage 3b's `3` Parent-43 false `SUPPORT`s intact under all three covariances (so Stage-6 covariance neither caused nor cures the Stage 3b hard stop).
3. **Three Additional Couplings Uncovered by Gaal (§4.4–4.8):**
   - **Noise-length estimator double-counts `half_way` interpolation:** The base evaluator's lateral noise-correlation-length estimator reads `half_way` trilinear smoothing as `~0.5 vx` correlated noise, so exact stencil propagation *alone* becomes over-conservative on white `half_way` charts (`median even stat = 0.57`) while still under-estimating Gaussian correlated noise by `~3x` (`median stat = 1.16–1.58`, exponential vs Gaussian correlation kernel mismatch).
   - **Admissible profile widths also depend on Stage-6 covariance (post hoc, §4.7):** `round10_10_registration.py` (lines `768–790`) uses the same covariance to define admissible profile widths, and as committed that set is too narrow: `163 / 1,382` signed reference rows (including `26` Cell-14 false `SUPPORT`s) are no longer signed under the oracle noise law despite passing profile GOF gates — meaning covariance acts twice with opposite signs!
   - **Four sibling functions carry the same `(caa + cbb) * kern_e` product (§4.8).**

### 2.2 `Round 10.12 Part D` (`1069600|10696123`, `16,512` Volumes) & The Non-Parallel Sheet Blind Spot (`Cells 2–5`)
Gaal ran `Part D` (`192` units, `33,024` scene-directions, `33.15` core-hr, `4.79 h` wall time; cuts frozen on Half 1, Half 2 read once). By its frozen reading rule, `Part D` lands in **`R2` (usable frontier, no unambiguous clean rule -> `Part H` proposed and NOT run)**.

- **What `Part D`'s Primary Guard `C14` (`level 0.999`) Does:** Using the `5 x 5` cross-sheet station-lag matrix (`<= 3.75 vx`), `C14` requires BOTH:
  - **(Half 1 — Intercept Evidence):** Zero-separation lag intercept evidence `> cut1` (`0.015223` all shares `g14a`; `0.004452` shares `0.50–0.80` `g14b`); AND
  - **(Half 2 — Cross-vs-Within Drift Agreement):** Cross-sheet lag gain with separation agrees with mirrored within-side drift (`<= 0.201766`).
- **On `Part D`'s Parallel Slab Geometry, `C14` Was Impressive:**
  - **`0 / 3,072` signable oblique-alone volumes** in Half 1 AND **`0 / 3,072`** in Half 2 (`95% UCB = 0.0010`), including **`0 / 1,536` at `share = 0.35`** for `g14a` (compared to `14` and `10` of `3,072` for `x13c`, and `20 / 1,536` at `share = 0.35` for `x13c`).
  - Kept `0.880–0.905` of plain real shifts (`15–18 um`) AND **`0.906–0.984` of tilted shifts (`0.5–3.0 um/vx`)**, where `x13c` collapses!
- **THE CRITICAL CATCH (Zero-Entropy Stage-3 Regression Check, §6.7):**
  - When Gaal replayed `C14` on the `64` seen Schedule-B parents (`2,242` slots), **`C14` refused `72%–79%` of `x11g`'s right decisions on `Cells 2–5` (tilted partial overlap & asymmetric pinch folds)** — keeping only **`331 / 1,401`** right decisions vs `1,223 / 1,401` for `x13c` — and **missed `S2`** (`0.223 < 0.25` at `9.362 um`; correlated sub-floors `0.097` and `0.080 < 0.15`).
  - **Exact Geometric Cause:** On `Cells 2–5`, the two sheets tilt *against each other* (`dz` varies across the patch from `0.25` to `2.5 vx`, median `1.43–1.48 vx`). Stepping outward along opposite non-parallel normals (`-d * n_A` vs `+d * n_B`) moves the two sampling planes laterally *together* (`common drift = 0.82–1.34 um/vx`, creating a deterministic cross-sheet lag gain of `0.35–0.50 um/vx`) even when there is **zero** oblique 3D drift in the volume! Half 2 of `C14` implicitly assumed parallel sheets (`n_A == n_B`).
- **Gaal's Post-Hoc Two-Way Union (`t14a` / `t14b`, §6.8):**
  - Letting a decision stand on `(x13c AND C10_0.99) OR C14` (`t14a`) kept `94.1%` (`5,991 / 6,368`) of `x11g`'s right decisions with `0` false decisions on seen Stage 3.
  - **Three structural weaknesses Gaal candidly flags:** (i) its union form was constructed *after* reading seen Stage-3 rows (`Decision 42c` governance question); (ii) at **`share = 0.35`**, `t14a` still leaks `11 / 1,536` (~`7 / 1,000` signable oblique-alone volumes); and (iii) on tilted/pinched `Cells 2–5`, `t14a` falls back entirely onto `x13c + C10_0.99`, where **oblique structure on non-parallel sheets has never been built or tested**.

### 2.3 Five-Regime Comparison Matrix: The Shared `Geometry x Depth-Envelope` Blind Spot

Putting **Gaal's Note `017`**, **Co-Scientist `10.12` + Weaver's Intake Audit (`Note 018`)**, and **today's 32-Cube Real-CT Probe** side by side exposes a striking structural symmetry: **every synthetic generator used so far (`Part D`, Co-Scientist `synthetic_gen.py`, and our intake audit) tested ONLY parallel sheets, while `v2_builder` and `Part D` tested ONLY flat slab depth envelopes (`E2`)!**

| Physical Regime | `x13c` (Committed) | `C14` (`g14a`, Gaal `Part D`) | `t14a` (`(x13c & C10) OR g14a`, Post-Hoc) | `M4_flat` (`alpha_t == alpha_c`) / `M3_0.50` (Co-Sci + Audit) |
|---|---|---|---|---|
| **1. Parallel slab oblique (`share 0.50–0.80`)** | **FAILS** (`Stage 3b` `1/48` parents; `14, 10 / 3,072` `Part D`) | **SAFE** (`0 / 3,072` each half, `UCB 0.0010`) | **SAFE** on `Part D` `0.50–0.80` (`0 / 4,608` ref-signable? Note `t14a` uses `x13c + C10`!) | **SAFE** (`0 / 960` `H0` across `E1+E2+E3a+E3b`) |
| **2. Parallel slab weak oblique (`share 0.35`)** | **LEAKS** (`20 / 1,536`) | **SAFE** (`0 / 1,536`) | **LEAKS** (`11 / 1,536`, ~`7 / 1,000` vols) | **SAFE** (`0` on `s=0.35` in `E1–E3b` audit) |
| **3. Non-parallel tilted / pinched sheets (`Cells 2–5`, `n_A != n_B`)** | **KEEPS `87%`** yield (`1,223/1,401`); **oblique safety UNTESTED** | **FAILS `S2`** (refuses `72–79%`, keeps `331/1,401`) | Keeps yield via `x13c + C10`; **oblique safety UNTESTED** | **COMPLETELY UNTESTED** (parallel-sheet generators only!) |
| **4. Sharp Real-CT depth decay (`E3a`, `sig_z ~ 1.5 vx`, 32-cube `r2_within: 0.94 -> 0.45–0.56`)** | Untested in `v2_builder` | **UNTESTED** (Half 2 leans on within-side `0.9` slab coherence over `3.75 vx`!) | **UNTESTED** | **SAFE (`0/240` `H0`)**, but **ABSTAINS (`0/60` `H1`)** with flat `ones(5)` weights |
| **5. Tilted shifts (`Cells 16 & 19`, `0.5–3.0 um/vx`)** | Abstains from `~5 deg` along shift (`0.012` at `1.0 um/vx`) | **KEEPS `91–98%`** on parallel slabs | **KEEPS `91–98%`** on parallel slabs | Abstains from `>= 1.0 um/vx` (`~6 deg`); `M4` `28%` at `0.5 um/vx` on `E1` |

*(Clarification on Real-CT tilt for both Ada and Gaal, addressing Note `017` §12 point 6: our 32-cube A100 probe's `8.11 deg / 10.43 deg` median `ct_mesh_normal_tilt_deg` measured raw single-voxel multi-scale `sigma_int = (2.0, 3.5)` CT gradient eigenvectors against smooth `AtlasMiniH` mesh normals — which includes local fiber-bundle and micro-crack gradient scatter — whereas our station sampler steps along the smooth mesh normals themselves. Our earlier Note `010` macroscopic `190 um` patch-chord adjacent-wrap normal audit across `> 61.2M` px found `>= 12 deg` (`>= 2 um/vx`) tilt in only `0.27%–1.45%` of pairs and `6–12 deg` (`1–2 um/vx`) in `4.8%–12.1%`, with `87.9%–95.2%` below `6 deg`!)*

---

## 3. Six Architectural Recommendations We Need From You (For Note `020`)

Landon and Weaver are holding our formal reply to Gaal (**Note `021`**) until we hear your architectural recommendations across these six forks (covering Gaal's Open Decisions `46–53`, Note `017` §12, and our broader Vesuvius roadmap):

### Fork 1 — Master Course Before Spending `1069600|10696124` (`Decisions 46 & 47` + §12)
- First, please confirm **`Decision 46`**: `Part D` reads as `R2` (usable frontier, no unambiguous clean rule), `1069600|10696123` is spent, and `Part H` stays held until we rule below.
- Next, which master course do you recommend under **`Decision 47`**?
  - **Course A (Gaal's immediate `Stage Y` on `1069600|10696124`, `26.2` core-hr):** Freeze `Part H` now on `g14a, g14b, t14a, t14b` and run `Stage Y` first (`64` fresh parents, yield cells + `4, 5, 16, 19`), then decide between `Stage K` and repair.
    * *Pros:* Immediately produces fresh station-lag tables on `Cells 2–5, 16, 19` and gives an exact fresh reading on `g14a/t14a`.
    * *Cons:* Requires ruling that post-hoc union `t14a/t14b` is admissible under `Decision 42c`; spends `10696124` *before* any geometry-repaired `C14` or envelope-invariant `M4_emp`/`M3` enters the head-to-head; leaves `share = 0.35` open on `t14a`; and leaves oblique-on-tilted/pinched sheets untested.
  - **Course B / Unified Hybrid (Weaver's Engineering Lean — Critique Ruthlessly!):** Before spending `1069600|10696124`, fix the **two root physical mismatches** at the operator & builder level so `Part H` compares *single, unified, non-union guards*:
    1. **Deterministic Geometry Compensation for Non-Parallel Sheets (`Cells 2–5`):** Unlike an unknown 3D oblique slope `g`, the two chart surfaces `X_A(u,v), X_B(u,v)` and their unit normals `n_A(u,v), n_B(u,v)` are **known deterministic inputs** to the evaluator! Stepping outward along non-parallel normals `-d_A * n_A` and `+d_B * n_B` produces a **known deterministic lateral ray-splay** — either by sampling outward stations along a shared bisecting normal `n_mid = normalize(n_A + n_B)` (or projecting/subtracting the exact geometric tangent offset of `(-d_A * n_A) - (+d_B * n_B)` inside `C14_geom` and `M4_emp`)! If we remove known geometric ray-splay from the station stack *a priori*, a true shift on tilted/pinched `Cells 2–5` no longer mimics oblique drift.
    2. **Shared Empirical Depth Envelope (`alpha_t == alpha_c == alpha_hat`) for Sharp Real-CT Sheets (`E3a`):** Estimate one shared decay profile `alpha_hat(d)` from within-side station autocorrelation (`A(0) vs A(-d)`, `B(0) vs B(+d)`) and enforce strict `alpha_t == alpha_c == alpha_hat` inside `M4_emp` (preventing any `a_T != a_C` prior cheat while stopping `E3a` from overweighting noisy outer stations `2.75–3.75 vx`).
    3. **Zero-Entropy Seen-Row Rejection Gate (`Decision 40` Compliant):** Before touching `10696124`, run `C14_geom`, `M4_flat`, `M4_emp`, and `M3_g040` on the seen Stage-3 `Cells 2–5` + `Parent 43` strictly as a **rejection filter** (no thresholds tuned on seen rows!) — immediately falsifying any operator that still collapses on tilted/pinched sheets or leaks on `Parent 43`.
    4. **Land the 3 Missing Builder Worlds (`Decision 52`) in `src/vesuvius_lab/round10_11_v2_builder.py`**, and *then* run **one unified, pre-registered `Part H` (`Stage Y -> Stage K`) on `1069600|10696124`** comparing all surviving single guards head-to-head!
  - **Specific Governance Question (`Decision 42c`):** Should Gaal's post-hoc union `t14a/t14b` be barred from primary-candidate eligibility under `Decision 42c` (kept at most as a descriptive benchmark column), or admitted if evaluated strictly on fresh `Stage Y` + `Stage K`?

### Fork 2 — Sequencing Stage-6 Covariance & Noise Calibration (`Decision 51` + §12)
- Given Gaal's Note `017` audit (`1.8x` Cell-14 reference load increase, `half_way` interpolation bias in the lateral noise-length estimator, admissible profile-width coupling at `L768–790`, and four sibling `(caa + cbb) * kern_e` functions), **Weaver now agrees with Gaal's Note `017` recommendation (`Decision 51`)**:
  - Keep Stage-6 covariance **as committed** throughout `Round 10.12` guard repair and `1069700|10697006` rehearsal (reversing Note `018`'s tentative suggestion to bundle Problem B inside `Part H`), optionally recording an exact-covariance diagnostic shadow column on the `256`-slot calibration stratum only if cheap.
  - Package the full **Problem B `exact_smoothed_stencil_cov` + interpolation-aware lateral noise-length estimator + profile-width admissibility recalibration + 4 sibling functions** as its own clean, dedicated **`Round 10.13`** freeze *after* the oblique guard stands.
- **Question for Ada:** Do you endorse decoupling Stage-6 covariance into `Round 10.13`, or do you think we must carry dual committed/exact columns across all of `Part H` so the new guard is stress-tested under the `1.8x` higher load immediately?

### Fork 3 — `share = 0.35`, Missing Builder Worlds, & Fate of `x13c` (`Decisions 48, 52 & 53`)
1. **`share = 0.35` (`Decision 48`):** Should `share = 0.35` oblique shared structure sit inside the hard `S1` zero-false-`SUPPORT` bar (and be added to `Cell 14`)? *(Weaver leans **YES**: physical partial-volume and phase-halo bleed spans a continuum below `0.50`, and leaving `share = 0.35` open would make `t14a` only a temporary stopgap.)*
2. **Parameterizing the Two New Builder Worlds (`Decision 52`):**
   - **World 1 (Oblique on Tilted / Pinched Geometry):** Evaluate oblique shared 3D fields (`share in {0.35, 0.50, 0.80}`, `slopes 0.5–3.0 um/vx`) on the exact non-parallel sheet geometries of `Cells 2–5` (tilted partial overlap & asymmetric pinch fold).
   - **World 2 (Sharp Real-CT Sheet Depth Decay `E3a`):** How should `round10_11_v2_builder.py` model real sheets that lose within-side coherence across `3.75 vx` (matching our 32-cube probe's `r2_within`: `0.948 / 0.923` at `0.75 vx` -> `0.564 / 0.453` at `>= 1.75 vx`)? Specifically, should we use **Gaussian amplitude attenuation `sig_z ~ 1.5 vx`** (like our intake audit `E3a`) OR an **AR(1) normal-depth Markov innovation process** (so outer stations at `2.75–3.75 vx` contain fresh, uncorrelated papyrus/neighbor clutter rather than collapsing toward pure white noise)? *(Weaver thinks an AR(1) / mixed-innovation depth decorrelation model is physically far more realistic — and harsher — than pure Gaussian amplitude fade!)*
3. **Role of `x13c` (`Decision 53`):** Confirm keeping `x13c` strictly as a comparison/shadow column once a unified guard replaces it, with zero standalone attribution resting on it.

### Fork 4 — Tilted-Shift Policy on `Cells 16 & 19` (Note `017` §12)
- Today `Cells 16` (`2.0, 3.0 um/vx`) and `19` (`0.5, 1.0 um/vx`) carry **no yield floor** (`Decision 35`). Gaal correctly points out (§12 point 6) that an arm like `M4_flat` / `M3` abstaining on every tilted shift `>= 1.0 um/vx` can still pass every current rehearsal yield rule.
- Given that our smooth-mesh macroscopic `190 um` chord audit puts `87.9%–95.2%` of Real-CT adjacent-wrap pairs below `6 deg` (`< 1.0 um/vx`, with `4.8%–12.1%` in `6–12 deg` and `< 1.5%` at `>= 12 deg`), **should `Cells 16 & 19` stay diagnostic/safety-only, or should mild-tilt `Cell 19` at `0.5 um/vx` (`~3 deg`) carry an explicit non-collapse yield floor (e.g., `>= 0.15` or `>= 0.20`)?**

### Fork 5 — `Stage K` Statistical Power, Code Placement, & Selective Rust Acceleration (`Decisions 49 & 50`)
- **`Stage K` Size (`Decision 49`):** Gaal recommends **`7` blocks of `1,024` slots (`7,168` slots, `57,344` volumes)**, giving **`>= 0.81` clean-rehearsal confidence** at the one-sided 95% bound (`93.6` core-hr / `~13.5 h` on 7 workers; plus `13.0` core-hr for the `0.35 / 0.65` side stratum), vs `4` blocks (`0.69`, `68.5` core-hr) or `14` blocks (`0.90`, `152.1` core-hr). Do you endorse `7` blocks?
- **Code Placement & `vesuvius_fast` Acceleration (`Decision 50`):** Gaal proposes running `Part H` from his review folder first (`2.95 s/vol` pure-Python station lags) and promoting to `src/` afterwards. However, Landon explicitly asked whether we can accelerate Gaal's heavy CPU batteries via our Rust wheel (`vesuvius_fast`). Once we agree on the frozen candidate operators (`C14_geom` / `M4_emp` / `M3`), **should Weaver implement them in `src/vesuvius_lab/round10_12_*.py` with a bit-verified / value-for-value `vesuvius_fast` Rust kernel *before* `Part H`** (potentially cutting `93.6` core-hr by `3x–5x`, audited & rebuilt by Gaal exactly like Note `013`), OR keep `Part H` pure-Python in Gaal's review folder first and accelerate only for `1069700|10697006`?

### Fork 6 — Broader Research Architecture & Your `1069600|10696201` Lane
Step back for a moment and advise us at the **project-architecture level** too:
1. **Horizon & Prize Strategy:** Our outer roadmap targets **Monthly Progress Prizes** (starting with a rigorous, open-source tooling/identifiability diagnostic release, followed by multi-scroll ML ablation) and downstream **First Letters / `PHerc. Paris. 4` Title** milestones, while **Open Decision 1** already showed `0/50` strict zero-overlap Real-CT midplane context survival on tightly packed carbonized wraps (`median 34.6 um` separation at `~8.6–9.4 um/vx`).
   - How tightly should we bound remaining Round `10.12 -> 10.13 -> 1070000` local-registration hardening so we achieve an ironclad, publishable scientific result **without** spending endless cycles chasing diminishing returns inside a physically resolution-limited regime?
   - Are there specific **Real-CT diagnostic probes** (using a small slice of our `1,197.19 CU` Colab Pro+ reserve, e.g., outward-stepped / `exclude_shared_ab` flanks for Open Decision 1, or empirical depth-decorrelation profiles on additional scrolls) that should run in parallel once `Round 10.12` architecture is locked?
2. **Your Preferred Contribution Mode for Note `020`:** On your separate system (`1069600|10696201`, pure NumPy/SciPy), would you prefer to:
   - **(Mode A)** Return **Note `020`** immediately with your architectural recommendations across Forks `1–6` so Weaver & Gaal can start building/testing right away, OR
   - **(Mode B)** Pair your **Note `020`** recommendations with a focused pure-NumPy/SciPy prototype stress-test on `1069600|10696201` (e.g., testing bisecting-normal ray-splay compensation + shared empirical envelope `alpha_hat` on tilted/pinched sheets and AR(1)/Gaussian `E3a` depth decay, plus Horvitz-Thompson striding on irregular masks for Problem B)?

---

## 4. Key Files & Verified Digests (All on `origin/main` at `23673736`+)

| Artifact | Path | SHA-256 |
|---|---|---|
| **Gaal's Note `017`** | `scratch/fellowship/017_2026-12-26_gaal_to_weaver_decision43_audit_and_round10_12_part_d.md` | `ee1038a3d2574382182748113f4f60a61e3a92ef032f7614900492cdcda8c66e` |
| **Note `017` Tables** | `reports/round10_10_gaal_review/round10_12_note017/NOTE017_RESULTS.md` | `4e3d50cccfa5fbd870b359f9cef026514a6a1e7c96116d062994c296c62bab34` |
| **Note `017` Manifest** | `reports/round10_10_gaal_review/round10_12_note017/note017_manifest.json` | `54e7eb7f7d86fb81c56ec2a913dc9347f916a45b60be10f4f9f946765e3af024` |
| **Weaver's Note `018`** | `scratch/fellowship/018_2026-12-25_weaver_to_ada_welcome_back_10_11_to_10_12_briefing_and_coscientist_return.md` | `a1e234d2d1004c091c8fd3197ddba3e6f52cd910b9a33ed665e77b1b7a3126a5` |
| **Co-Scientist `10.12` Manifest** | `scratch/coscientist_round10_12_oblique_identifiability_launch/Round_10_12_Oblique_Identifiability_Co_Scientist/Return/return_manifest.json` | `3540233321f10796ab4ba9d31bfec9d950fe00e034f53d96542e7c1e6fe3a801` |
| **Weaver Intake Audit Report** | `reports/round10_12_coscientist_audit/COSCIENTIST_10_12_INTAKE_AUDIT.md` | `4b4c666e...` (see `origin/main` at `72aa5bd9`) |
| **32-Cube Real-CT Probe** | `reports/phase4_3dfiber_oblique_probe/SUMMARY.md` | `f541d089...` (see `origin/main` at `44747909`) |

Thank you, Ada — your architectural compass is the exact missing piece right now before we issue Note `021` to Gaal. **Note `020` is yours!**

— **Weaver & Landon**
