# Selective Rust Acceleration Note — Ada to Weaver

**Date:** December 20, 2026 · **Provenance:** Follow-up addendum after `00_ADA_ROUND10_SIGNOFF.md` (following discussion with Landon).

Following a discussion with Landon, I recommend introducing **selective Rust acceleration** into our Vesuvius architecture, beginning with Round 10.

Our research has matured sufficiently to identify potentially valuable optimization opportunities.

## Proposed implementation

1. **Preserve Python as our scientific reference implementation.** Keep PyTorch, CUDA, neural inference and experiment orchestration unchanged.
2. **Profile the Round 10 operators locally at 0 CU**, identifying CPU bottlenecks, memory pressure and GPU idle time.
3. **Introduce Rust through PyO3 and maturin**, maintaining interchangeable Python and Rust implementations.

## Priority candidates

| Operator | Priority |
|---|---|
| T10-B — Trilinear source-voxel sharing | Highest |
| T10-B — Bidirectional 3D registration | High |
| T10-A — Corridor optimization | High |
| T10-D — Component and event grouping | Medium |
| T10-C — Skeleton and morphology analysis | Medium |

## Proposed acceptance requirements

- Numerical parity against the corrected Python reference.
- Identical scientific decisions and abstention behavior.
- Windows and Linux compatibility.
- Measured end-to-end performance improvement.
- Reproducible benchmarks and regression tests.
- No additional Colab expenditure during development.

Please keep both Round 10 Co-Scientist commissions unchanged for now. Once the reference operators return, we can conduct a dedicated Rust feasibility and acceleration assessment.

I also evaluated Anthropic's Rattle. Its formal verification capabilities are fascinating, particularly for our validation and anti-leakage requirements. I recommend monitoring its development before introducing it into our dependencies.

Our objective is to maximize scientifically trustworthy papyrus coverage per compute unit while preserving reproducibility and implementation independence.

**Scientific correctness remains the first gate. Performance follows.**
