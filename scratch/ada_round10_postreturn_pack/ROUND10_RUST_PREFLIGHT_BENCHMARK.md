# Round-10 Selective Rust (`vesuvius_fast`, PyO3 + maturin) Pre-Flight & `B3-2` Benchmark

- **Generated (UTC):** `2026-12-21T02:25:58.101499+00:00`
- **Compute Units Spent:** `0.00 CU` (local Tier-1 CPU benchmark on cached Wave-10 replay surfaces)
- **Host:** `Windows-11-10.0.26300-SP0` | Python `3.12.16`
- **Rust Extension:** `vesuvius_fast v0.1.0` (`abi3-py3.12`, `20` Rayon threads)
- **All Parity Gates Passed:** `True` (canonical Python remains default `backend='python'`)

## Real Wave-10 Surface Results (Python Reference vs. Rust `vesuvius_fast`)

| Case | Operator | Python Wall (ms) | Rust Wall (ms) | Speedup | Python Peak Traced RAM (MB) | Rust Peak Traced RAM (MB) | Parity | Max Abs Diff |
|---|---|---:|---:|---:|---:|---:|:---:|---:|
| `PHerc0800_B04_W12_W13` (`657x1660`) | `T10-B_B3_2_max_contributor_attribution` | 72,122.0 | 25.2 | **2867.46x** | 15.3 | 16.72 | PASS | `0.00e+00` |
| `PHerc0800_B04_W12_W13` (`657x1660`) | `T10-B_trilinear_source_voxel_sharing` | 42,751.5 | 1,059.9 | **40.34x** | 2,348.9 | 0.00 | PASS | `0.00e+00` |
| `PHerc0800_B04_W12_W13` (`657x1660`) | `T10-B_all_integer_lag_ct_ncc` | 24,610.4 | 184.9 | **133.13x** | 42.6 | 0.06 | PASS | `0.00e+00` |
| `PHerc0800_B04_W12_W13` (`657x1660`) | `round10_triangulated_sheet_area_and_arc` | 166.0 | 1.7 | **99.74x** | 151.6 | 0.00 | PASS | `0.00e+00` |
| `PHerc0813_B02_W24_W25` (`657x4077`) | `T10-B_B3_2_max_contributor_attribution` | 23,652.8 | 18.8 | **1259.92x** | 10.8 | 16.72 | PASS | `0.00e+00` |
| `PHerc0813_B02_W24_W25` (`657x4077`) | `T10-B_trilinear_source_voxel_sharing` | 79,845.3 | 1,954.7 | **40.85x** | 4,065.6 | 0.00 | PASS | `0.00e+00` |
| `PHerc0813_B02_W24_W25` (`657x4077`) | `T10-B_all_integer_lag_ct_ncc` | 43,828.6 | 448.3 | **97.77x** | 73.7 | 0.06 | PASS | `0.00e+00` |
| `PHerc0813_B02_W24_W25` (`657x4077`) | `round10_triangulated_sheet_area_and_arc` | 404.5 | 2.1 | **195.51x** | 372.3 | 0.00 | PASS | `0.00e+00` |

## Large-Strip Full-Height `B3-2` Rust Throughput (`657 x 1024` Real Wrap Coordinates)
- `PHerc0800_B04_W12_W13`: `672,768` active pixels in **`446.8 ms`** (`backend='rust'`, `±2 vx` in `±8 vx` stack).
- `PHerc0813_B02_W24_W25`: `532,855` active pixels in **`424.1 ms`** (`backend='rust'`, `±2 vx` in `±8 vx` stack).

## Scientific Correctness & Provenance Notes
- **Zero changes to locked Wave-10 code or Round 10A/10B prompts:** Python remains canonical default (`backend='python'`).
- **Strict Parity Gate:** Every row passed `verify_rust_vs_python_parity` with identical discrete decisions/abstentions (`status`, `identifiable`, `abstention_reason`, `insufficient_stack_support`, `abstain_no_exclusive_evidence`, exact integer voxel & tie counts) and float parity `<= 1e-6`.
- **Benchmark Load Caveats:** (1) `T10-B_all_integer_lag_ct_ncc` executes a `SYNTHETIC_BIDIRECTIONAL_BENCHMARK_LOAD_ON_REAL_CT_SURFACES` (`max_lag_px=12`, `1,250` masked NCC evaluations) directly across adjacent stitched wrap grids; (2) `T10-B_B3_2_max_contributor_attribution` uses real 3D wrap coordinates/normals/mid-surface predictions paired with a deterministic depth-decaying synthetic `±8 vx` stack for apples-to-apples Python-vs-Rust attribution timing.
