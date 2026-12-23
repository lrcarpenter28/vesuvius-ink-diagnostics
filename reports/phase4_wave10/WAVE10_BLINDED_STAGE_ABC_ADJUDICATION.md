# Wave-10 Unsealed 2-Reviewer Stage A/B/C Adjudication — Corrected Record (v2)

**Date:** 2026-12-20 · **Compute Cost:** `0.00 Colab CU` (Local RTX 3080) · **Code Digest:** `556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323` (unmodified)  
**Audit Reference:** Ada's offline verification (`00_ADA_ROUND10_SIGNOFF.md` + `reports/round10_brief_review/manifest.json`).  
**Headline Status:** **`0` unread letters established.** Original Stage-A/B/C panels and historical v1 locked reads remain frozen untouched for provenance (`HISTORICAL_V1_UNSEALED_STAGE_ABC_PRIVATE.json`), while the two invalid calibration claims below are formally withdrawn before freezing Wave 10.

---

## 1. Formal Withdrawals & Record Corrections (`Ada §1`)

1. **Withdrawn — `SITE_03` vs. `SITE_07` Positive-vs-Negative Calibration Claim:**
   - Independent verification (`reports/round10_brief_review/verify_adjudication.py`) proved that inside `pherc1447_w058_control_bundle.npz`, **`0` of `37,920`** in-bounds `463 × 463` windows with `>= 95%` evaluation coverage had zero ink (minimum ink count `35,203`; global minimum `34,579`).
   - In `local_replay_wave10_targets.py` (`L 2292`), `np.where` therefore filled every element with `-1.0` and `argmax` silently selected `(0, 0)`. As a result, **`SITE_03` (`56,642 / 184,759 = 30.66%` ink; `25,104` central-2mm ink) and `SITE_07` (`60,936 / 170,198 = 35.80%` ink; `22,455` central-2mm ink) shared `182,422 / 214,369` (`85.10%`) of their pixels and BOTH contained GT ink labels.** Stage C also supplied binary GT masks to panels titled `"Orig CHAMP"`.
   - Both locked reads are preserved strictly as historical inter-reader agreement observations (`5/10` continuity, `8/10` neighbor contact, `7/10` mineral, shared `{08, 09}` candidate-or-uncertain with Reviewer 2 also marking `{02, 05}` uncertain), with **zero claim of detection accuracy or raw-CT carbon-ink radiometric equivalence**.
2. **Withdrawn — "Bright Band Contradicts Ink" Rule:**
   - The Stage-A viewer mapped reference foreground `p98.5` (`~152.21` on 8-bit `PHerc0800`) to white. Across the central `2 × 2 mm` square pooled over `nu ∈ {-1, 0, +1}`, **`2.26%`** of `SITE_08` interpolated samples rendered white while only **`0.156%`** of nearest stored `uint8` samples hit `255` (`SITE_09`: **`3.64%`** display-white vs. **`0.012%`** nearest `uint8 == 255`).
   - White display pixels cannot identify detector saturation, crust chemistry, or ink absence. High attenuation is retained strictly as a **warning** (`SCROLL_ANATOMY.md` `S 181, 330, 341`), keeping material and ink identity open.

---

## 2. Corrected Working Dispositions for Development (`Ada §1 L31–37`)

| Site(s) | Working Identity | Corrected Development Disposition |
|---|---|---|
| `SITE_01`, `02`, `05` | Quiet / unactivated stress controls | **Cavity & compression stress cases.** Verify which accepted `3 mm` tiles contain these annotations before claiming fold-classifier misses. A quiet prediction cannot certify ink-free tissue. |
| `SITE_03`, `07` | Overlapping `PHerc1447 w058` GT ink crops | **Excluded from calibration** (`85.10%` overlap; both labeled positive). Preserved frozen in historical v1 only. |
| `SITE_04` | `PHerc0813 B02 W25` | **Coverage gap + missed `W24` comparison.** Gap-filled wedge recovers real CT (`median 104.7`) with lower prediction (`p99 = 0.3048`). `W24` sits at Euclidean median `35.01 µm` (`3D pred NCC = 0.5589`, directional `±3 vx` shell proxy `44.72%`, two-sided `6.5 vx` union `88.1%`). Both CT registrations are weak (`0.0681`, `0.0839`). Retain ambiguous contact and rim review; sole cause and flake identity remain open. |
| `SITE_06` & `09` | `PHerc0800 B04 W6` / `W5` | **Plausible coupled rim and patch** (Euclidean median `48.27–52.74 µm`). Keep both components linked for review; show each neighbor separately before asserting a single delaminated sheet. |
| `SITE_08` | `PHerc0800 B04 W13` secondary | **Separate unresolved interface feature** (Euclidean median `55.21 µm` to `W12`; `2.26%` display-white vs. `0.156%` nearest `uint8 == 255`). Keep accessible independently of `W12/W13`. Broad outer CT medians (`71.8–79.0`) show material in field; establish local sheet path before claiming ownership. |
| `SITE_10` | `PHerc0800 B04 W12/W13` | **Strong shared-response case** (Euclidean median `34.69 µm`, registered `pred NCC = 0.7481`). Review both faces together; fused anatomy and unique owner remain unproven. |

---

## 3. Quantitative Replay Caveats Logged Before Freezing Wave 10 (`Ada §2`)

- **`PHerc0813 B00` Mixed Provenance:** Report **`42/42` would-skip on local replay + `0/389` from original reported controls and valid bands** (first two cached coarse slices had max `0`, turned into all-ones foreground by `G 313`; do not estimate population false-discard risk from selected clustered cubes).
- **Plan Scope & Ranking Instability:** `10/10` crop counts and `9/9` valid-band arc lengths matched; historical origins were not archived; `PHerc0800 B04` local winner was `W13` (`0.83093`) vs. original Colab `W12` (`0.81095`).
- **Corridors & Surface Area:** Eight wide bands had `4–7` centerline dropouts (`0` uncapped); preliminary two-row (`33–39` distinct cubes) still had dropouts on `6/8` and improved longest run on `5/8`. Because `L 327` differentiated by sample index while `L 1406` multiplied by `actual_ds_vx`, serialized area ratios (`1.0121` and `1.0257`) are marked pending triangulated unit-plane repair; keep track area separate from unique tissue area.
- **Grid-Shift Realized Relative `(Y, X)` Phases:** `(+36, -16)` vx across `30` `PHerc0800` cubes and `(+96, -32)` vx across `20` `PHerc0813` cubes mixed with `15` `(0, 0)`-phase gap fillers (`W25` `r = 0.9592` uses `69.55%` common mid-surface support; cube seams and axial effects remain possible).
- **CT Registration Caveats:** Swapping identical arrays/masks forced `0` reciprocal error on a unique peak, and odd search radii (`29`, `27`) with `step=2` omitted `(0, 0)` and even lags (`W6/W7` peaks at `(0, 0)` under all integer lags; `W25/W24 = 0.0681` and `W25/W26 = 0.0839` remain weak).
- **Denominator Separation:** Distinguish Euclidean observed medians (`48.27 µm` `W6→W5`, `52.74 µm` `W5→W6`, `34.69 µm` `W12→W13`, `35.01 µm` `W25→W24`) from signed-normal projections (`42.6, 46.4, 30.4, 32.5 µm`), and separate two-sided `6.5 vx` union (`88.1%`) & pooled Stage-C neighbor `p99` (`0.909`) from directional `±3 vx` shell proxy (`44.72%`) and actual positive-weight trilinear contributors.

---

## 4. Round-10 Sign-Off & Selective Rust Roadmap

- **`GO` for Two Parallel Standalone Co-Scientist Commissions (`round10.v1` schema):**
  - `Round 10A` (`T10-B` Ownership & Uncertainty + `T10-D` Review Selection)
  - `Round 10B` (`T10-A` Placement & Continuity + `T10-C` Substrate & Morphology)
- **Strict Holds:** Hard vetoes, active scientific skips, neural retraining, inferential LOBO, paid Wave 11, and public pushes before Jan 1, 2027 remain on **HOLD** until local repaired controls and disjoint sealed acceptance gates pass.
- **Selective Rust Acceleration (`PyO3 + maturin`):** Keep Python as the canonical scientific reference implementation; keep both Round-10 prompts unchanged; profile returned operators locally at `0 CU` (`T10-B` trilinear source-voxel sharing [Highest], `T10-B` bidirectional 3D registration [High], `T10-A` corridor optimization [High], `T10-D` grouping [Medium], `T10-C` morphology [Medium]) and require exact numerical & scientific decision/abstention parity across Windows and Linux. Monitor Anthropic's `Rattle` without adding it as a dependency.
