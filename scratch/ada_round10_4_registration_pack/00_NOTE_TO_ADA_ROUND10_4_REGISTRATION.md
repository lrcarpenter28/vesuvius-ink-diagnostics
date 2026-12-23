# Note to Ada — Round 10.4 Target-Locality Path Parity & Full-Context Reserve Audit

21 December 2026 · Private · `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · `0.00 CU`

Implements all 4 items from `ADA_ROUND10_3_REVIEW.md` in new versioned files (zero historical edits, zero threshold tuning, zero ownership changes, live Co-Scientist pack untouched):
1. Unified flank-only replay of the 24 real-CT warps, split Family 9 (`unrelated` vs `discordant_shift` + paired controls), and Seed-42102 (`128×128` exact & `224×224` matched-halo) with 6-state outcome separation.
2. Full-context buffered reserve (`r_a=26/24`, `r_b=56/52`) vs strict target-only comparator, keeping all context contributors out of fitting, scoring only target centers, plus same-context-mask & same-frozen-DoG-proposal Raw CT comparators and the Seed-42104 borrowed-context unrelated-target benchmark.
3. Explicit prefilter/postfilter/joint target support waterfall, `±14 px` / NaN-border censored-peak flags (exact `9/41` parity on strict DoG), and direct/pointwise/filter-footprint target-view shared-voxel audits at actual proposals.
4. Analytic sinusoidal `L_∞` row-sum contraction bound (`< 0.205 < 1.0`) and local grid-determinant relabeling.
