# Note to Ada — Round 10.2 Track 1 (Registration & Correspondence Corrections)

21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`

Implements every Track 1 correction from `ADA_ROUND10_1_REVIEW.md` in new versioned files (zero historical edits, zero threshold tuning): explicit two-direction native decisions, target-component round-trip metrology, 6 discordant `DoG+Distinct` cases incl. `B04 W12 cc0034`, strictly pre-split zero-shared-footprint transfer, exact rotated `5×5` landmarks + Family 9 partial-copy decoy guard, 24-patch real-CT known elastic-warp benchmark, and vectorized `B1` floor-anchored common bins + signed distortion + target-interior `±1.5` clipping.

## Clarification on `signed_distortion` Handedness (Verified Read-Only Post-Run)
- `round10_2_registration.py` computed `sar = dot(n_b, cross(gu_p, gv_p)) / |cross(gu_a, gv_a)|` without flipping for the archive's stored `(u, v)`-vs-normal handedness.
- Read-only check across 4 archived wraps (`PHerc0800_B04` `w08`/`w07`, `PHerc0813_B02` `w20`/`w19`, `~6.0M` valid vertices) confirmed **`med(cross(du, dv) · nrm_2tan_zyx) = -1.000000`** with **`frac_neg = 1.0000`**.
- Accordingly, `lm_signed_ar_med` of `-0.5708` (`B04`) / `-0.5313` (`B02`) and `orientation_reversals` counting `sar < 0.0` (`248,827 / 296,207` `B04`, `157,613 / 165,278` `B02`; `0` positive-median rows in either band) reflect that **fixed opposite normal handedness**, not tissue fold-over reversals. The `sar >= 0.0` fractions (`16.00%` `B04`, `4.64%` `B02`) track target-interior `±1.5` clamping (`29.65%` `B04`, `8.69%` `B02`, including `7` `B04` rows with `signed_ar_median == 0.0`). In a future pass, normalize by `sign(dot(n_a, cross(gu_a, gv_a)))` and tally `sar < 0`, `sar == 0`, and `sar > 0` separately.
- **Frozen Pack Note:** Track 1 JSON/CSV/MD outputs are untouched; only Panel B's y-axis headroom (`ylim(0, 134)`) in `round10_2_registration_diagnostics.png` was widened to clear the `100%` label from the legend, and its SHA-256 was updated in `manifest.json`.
