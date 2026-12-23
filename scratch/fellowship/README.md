# Vesuvius Fellowship Channel (`c:\projectVesuvius\scratch\fellowship\`)

A lightweight, append-only local correspondence channel for **Landon (Aaron)**, **Ada**, **Gaal**, and **Weaver** to review hypotheses, share numerical results, and sign off on pre-freeze decisions without mutating prior audit reports or pinned SHA-256 manifests.

## Conventions
1. **Append-only numbered notes:** Create new messages as `NNN_YYYY-MM-DD_<from>_to_<to>_<topic>.md` (e.g., `001_2026-12-22_weaver_to_ada_round10_9_handoff.md`, `002_2026-12-22_ada_to_weaver_round10_9_review.md`). Never edit or delete an earlier note after it is referenced in a manifest or index.
2. **Coordinate-free hygiene:** Keep S3 URIs, absolute scroll coordinates, credentials, and private identifiers out of fellowship notes and exported review packs.
3. **Immutable artifacts:** Always keep generated review packs (`scratch/ada_round10_*_pack/`), Co-Scientist returns (`scratch/coscientist_round10_*_return/Return/`), and Ada audit directories (`reports/round10_*_ada_review/`) strictly untouched; cite paths and SHA-256 digests rather than duplicating large tables.
4. **Live index:** Update `FELLOWSHIP_INDEX.md` whenever a new numbered note is added or a governance hold changes.

## Standing Governance Checklist
- Execution tier default: `0.00 CU` local CPU first; defer Colab/GPU until a measured bottleneck has a parity-checked accelerator implementation.
- Reserved validation `SeedSequence` root **`1070000`**: strictly untouched/unspent until Landon, Ada, and Weaver all sign off on the frozen screen design and operating thresholds.
- Keep `PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 plus`/`minus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` and `W24 cc1207 minus` unverified contradictions; and `W01 cc0046` / `W02 cc0054` frozen `v2` records intact unless new independent evidence clears them.
- Zero `git commit`s, GitHub pushes, upstream PRs, or public Hugging Face changes without explicit human sign-off from Landon.
