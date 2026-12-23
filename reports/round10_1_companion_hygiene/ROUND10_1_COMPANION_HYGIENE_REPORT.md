# Round 10.1 Track 2 — Companion Hygiene Summary (Strictly Separated from `B2`)

- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `953.5 s` · **Peak RSS:** `4560.08 MiB`

## 1. `A3` Repaired Valid-Pair Audit (41 Archived Wraps)
| Band | Raw Folds | Fixed Folds | Raw Jumps | Fixed Jumps | No Valid Pair | Partial Pair | Centerline Mixed Edges | Uncovered Tissue |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `PHerc0800_B04` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `unavailable_no_independent_native_mask` |
| `PHerc0813_B02` | 7377 | 0 | 16 | 0 | 4201 | 6413 | 391 | `unavailable_no_independent_native_mask` |

## 2. `A4` Pure Shifted-Only vs Same-Phase Gap-Fill Audit (`mod 192`)

- **`PHerc0800_B04`**: total=30, shifted=30, gap-fill=0, exact_tuple_matches=0
- **`PHerc0813_B02`**: total=35, shifted=20, gap-fill=15, exact_tuple_matches=0

## 3. Ownership State-Machine Repair & Uncapped `B3` Parity
- `ownership_eligible`: `3/72 -> 2/72` (flipped: `['PHerc0813_B02_w00_cc0060']`).
- Uncapped full-mask Rust-vs-Python `B3-2` parity: `10/10` passed (`max_abs_diff=0.0`).
- `D` fixed-grouping (`score_independent_id`) identical selected faces at `360s`: `True`; before-vs-after flag-fix identical at `360s`: `True`.

## 4. Vectorized Python `joint_exclusivity` Benchmark
- Real-CT `72`-comp baseline: `v2 = 1298.866 s` -> `opt = 2.6753 s` (`485.51x`).
- High-success `60/72` (`220×220×17`): single `1600 px` parity=`True` (`ref=2.8153 s` -> `opt=0.1374 s`, `20.5x`); full `72`-comp=`6.608 s`.

## 5. Reconstructed 144-Slot Side Correlation Medians
| Band | Verified n | Rejected n | Sup B3 Diag | Unsup B3 Diag | Med r_all_matched | Med r_excl | Med delta_r_matched | Quar r_excl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0800_B04` | 5 | 62 | 61 | 1 | 0.6972 | 0.3783 | 0.3189 | -0.107 |
| `PHerc0813_B02` | 5 | 65 | 65 | 0 | 0.649 | 0.2522 | 0.439 | -0.0685 |
