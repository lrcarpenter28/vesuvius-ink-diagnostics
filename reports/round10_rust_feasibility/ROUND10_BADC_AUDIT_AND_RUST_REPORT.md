# Round-10 Co-Scientist (`10A` + `10B`) `B → A → D → C` Audit & Selective Rust Feasibility Report

- **Date (UTC):** `2026-12-21`
- **Cloud Compute Units Spent:** `0.00 CU` (all archiving, vendoring, compilation, testing, and Wave-10 real-surface benchmarking executed locally on Tier-1 Windows)
- **Verification Suite:** `58 passed in 34.71s` (`0` failures, `0` warnings) across `test_round10_foundation.py` (`8`), `test_rust_vesuvius_fast_parity.py` (`11`), `test_phase4_turn10a_operators.py` (`23`), and `test_phase4_turn10b_operators.py` (`16`).
- **Locked Wave-10 Four-File `code_digest`:** `556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323` (unmodified)

---

## 1. Scientific Review of Round 10A & 10B Returns (Ada's `B → A → D → C` Priority Order)

Both standalone Co-Scientist commissions returned self-contained, deterministic (`seed = 42`), falsifiable Python `3.12` reference tournaments covering both native-voxel scan domains (`8.640 µm` and `9.362 µm`) with zero neural retraining, zero prediction mutation, zero active scientific skips, zero hard vetoes, and explicit kill criteria.

### Priority 1 · `T10-B` Bidirectional Ownership & Artifact Warnings (`10A`, `turn10a_operators.py`)
- **Winning Stack (`B1-2 + B2-2 + B3-2 + B4-2`):**
  - **`B1-2` Physical Bidirectional 3D Neighbor + Terminal-Ray Probe:** Recovers both overlooked `-1` contacts and nonconsecutive `+1` physical neighbors via 3D KD-tree search over mid-surface two-tangent normals, separates signed normal / Euclidean / tangential residuals, detects fold-backs, track swaps, and projection collisions, and casts CT-only outer rays beyond terminal tracks (`unresolved_outer_interface` vs `confirmed_outer_void`).
  - **`B2-2` CT-Only Disjoint-Tile Bidirectional Registration:** Explicitly defeats the swapped-argument symmetric ZNCC tautology (`B2-1`: `2.13e-11 µm` false cycle error on white noise and `1.79e-13 µm` on periodic fibers) using spatially disjoint checkerboard macro-tiles (`A_even -> B` vs `B_odd -> A`), held-out CT patch ZNCC, and peak-to-second-peak margin (`r1 - r2 >= 0.06`), passing `(0, 0)`, even `(+4, -6)`, and odd `(-3, +5)` shifts while rejecting noise and periodic fibers.
  - **`B3-2` Per-Pixel Max-Contributor Weight Tracing + Exclusive Recomputation:** Cleanly separates geometric proximity (`1.00`), potential stencil union (`0.333` at `±3 vx`), and actual per-pixel max-contributor sharing (`0.004` on `30.2 µm` single-face contacts vs `0.644` on shared contacts) with equal tie splitting, crop-blend weights, `±8 vx` stack support, and explicit abstention when exclusive signal vanishes.
  - **`B4-2` Multi-Cue Non-Veto 5-Disposition Router:** Separates void-hugging clipped rims (`intact_continuation = 0.000` -> `rim_adjacent_review`) from true truncated strokes (`intact_continuation >= 0.82` -> `supported_localization`) with `hard_veto_applied = False` and full compatibility when Commission 10B `C` features are absent (`None`).

### Priority 2 · `T10-A` Continuity, Input Validity & Corridor Efficiency (`10B`, `turn10b_operators.py`)
- **Winning Stack (`A1-M1 + A2-M2 + A3-M1 + A4-M2 + A5-M1/M2`):**
  - **`A1-M1` Masked 3D Structure Tensor + Normal-Ray Modulation + Resampling:** Rejects `3/3` confirmed technically invalid chunks (`all_zero`, `nan_slab`, `blank_constant`) while retaining sparse intact tissue, `68°`-tilted sheets, and rescuing weak-probe (`< 0.01`) informative bands in shadow-only mode.
  - **`A2-M2` Minimax-Gap Adaptive Corridor + Perfect-Coverage Defect Diagnosis:** Under matched `30`-cell budget on corrugated bands, eliminates all dropouts (`34.89 mm` longest run vs `21.78 mm` two-row and `7.67 mm` legacy cap-14) and separates `cavity`, `fold`, and `track_switch` failures that occur even at `100%` cube coverage.
  - **`A3-M1` Exact Arc + Single-Jacobian Area + Sliding Physical Windows:** Matches analytical cylinder ground truth to `4e-6` relative error at both pitches (`8.640` / `9.362 µm`), separating `±8 vx` stack validity from center-lamina tissue validity.
  - **`A4-M2` Modulo-192/208 Phase-Asserted Paired Block-Bootstrap Seam Test:** Exposes localized cube-edge displacement (`12.87 µm` edge vs `2.48 µm` interior `p95`, `+1.202 µm` paired excess) hidden behind global `r = 0.9041`.
  - **`A5-M1/M2` Full Ledger + Cluster-Collapsed Clopper-Pearson Bound:** Demonstrates that `0/389` cubes across `12` physical clusters yields `U_0.95 = 22.09%` (`12.07%` Kish DEFF at `rho = 0.50`), requiring `n_eff >= 299` independent usable units at `k = 0` to reach `<= 1%` risk — keeping active scientific skipping strictly unauthorized.

### Priority 3 · `T10-D` Anti-Transitive Dual-Face Grouping & Budgeted Nomination (`10A`)
- **Winning Stack (`D1-2 + D2-2`):** Complete-linkage clique clustering eliminates `A–B–C` transitive chaining and same-track/parallel-wrap suppression (`0` inappropriate mergers). Sublinear cost damping (`(cost_min)^0.15`) protects honest `110 s` dual-face `ambiguous_contact` bundles and `90 s` `unresolved_outer_interface` reviews from linear-ratio starvation (`0.000` conditional baseline loss, `2/2` dual-face visibility in `960 s`, `0` items nominated on empty noise band). Exact power theorem confirms certifying a one-sided 95% paired recall-loss bound `<= +2.0 pp` at zero losses requires `K >= 149` independent verified blocks/events.

### Priority 4 · `T10-C` CT-Only Substrate & Optional Stroke Morphology (`10B`)
- **Winning Stack (`C1-M2` + optional `C2-M1/M2`):** Masked physical Weingarten curvature + compression + turn-back (`C1-M2`) raises clean-boundary interior fold recall from `0.0%` to `100.0%`, cuts missing-boundary false alarms from `100.0%` to `0.0%`, and preserves `observable_cavity` flags under low tissue support. Optional non-vetoing skeleton/superlevel-barcode descriptors (`C2-M2`) cut review time at matched `90%` positive recall from `64.17 min` to `23.75 min` (`-63.0%` with `C1` rim mask; `31.25 min` without `C1`) while retaining `85%–95%` tiny-mark recall and `100%` thick/truncated-stroke recall.

---

## 2. Cold-Eyes Real-CT Audit Catches & Mitigations Implemented (`round10_integration.py`)

Before running any real-CT development sweep, our line-by-line code review identified and resolved five concrete engineering/scientific hazards (leaving the vendored reference modules scientifically unmodified):

1. **`A2-M2` Synthetic Oracle Curve Shortcut (`turn10b_operators.py:1437`):** In 10B's synthetic harness, `moving_aperture=True` reads `guide.true_sheet_xy_vox` up front. Implemented `plan_corridor_a2_m2_causal(...)` which forbids reading `guide.true_sheet_xy_vox` pre-acquisition (`GUIDE_ONLY_PRE_ACQUISITION`) and applies a per-step jump clamp (`max_step_jump_vox = 12.0`) when updating causally from observed CT probes/cubes so track switches cannot yank the moving aperture off-sheet.
2. **`C1` Hardcoded `3.0 mm` Tile Span (`turn10b_operators.py:2458, 2584`):** 10B computed `step_mm = 3.0 / H` assuming every tile is `3.0 mm` high. Implemented `classify_substrate_c1_physical_tile(..., pixel_step_mm=...)` scaling Weingarten curvature, `0.08 mm` smoothing, and cavity/tear areas by actual physical voxel/pixel pitch.
3. **`B1-2` Full-Wrap KD-Tree Rebuild (`turn10a_operators.py:901`):** Rebuilding `cKDTree` over all `2.68M` vertices of every wrap per component is prohibitive on `38 mm` bands. Implemented `b1_physical_bidirectional_3d_culled(...)` with a 3D padded bounding-box filter + `2`-px 2D gradient halo, verified to match full `B1-2` bit-for-bit on neighbor IDs, metrics, and geometry flags.
4. **`B2-2` 3D Surface Projection Coupling Note:** On real curved 3D wraps, `B2-2`'s disjoint-tile FFT ZNCC should be fed independently 3D-normal-projected surfaces (`ct_b_on_a` along `n_A` and `ct_a_on_b` along `n_B`) so true 3D geometric reverse correspondence combines cleanly with split-tile out-of-fit CT validation.
5. **Windows Portability & Profiler Bug Fixes:** Added a logged Windows `PeakWorkingSetSize` fallback for Linux-only `import resource` in `turn10b_operators.py`, fixed `profile_round10_operator` in `round10_foundation.py` to forward `backend` automatically to inspected dual-backend functions, and added recursive nested-dict comparison to `verify_rust_vs_python_parity`.

---

## 3. Selective Rust (`vesuvius_fast`, PyO3 + maturin `abi3-py312`) Real-Surface Assessment

- **Toolchain:** Zero-UAC user-space `LLVM-MinGW (UCRT)` (`clang 23.1.8`) + `rustup` (`rustc 1.100.1`, `stable-x86_64-pc-windows-gnullvm`) + `maturin 1.16.0` building a single `cp312-abi3` wheel (`crates/vesuvius_fast/`), plus Linux wheel-cache script `scripts/build_vesuvius_fast_wheel.sh` for Colab Python `3.14`.
- **Canonical Reference Preserved:** Python (`backend="python"`) remains the default everywhere; Rust (`backend="rust"` / `"auto"`) is strictly interchangeable and gated by `verify_rust_vs_python_parity`.

### Measured `0-CU` Real Wave-10 Surface Speedups (`PHerc0800 B04 W12↔W13` & `PHerc0813 B02 W24↔W25`)

| Case | Operator | Python Wall | Rust Wall | Speedup | Python Traced RAM | Rust Traced RAM | Parity (`Max Abs Diff`) |
|---|---|---:|---:|---:|---:|---:|:---:|
| `PHerc0800 B04` (`W12↔W13`) | **`B3-2` Max-Contributor Attribution (`128×256` strip)** | `72,122.0 ms` | **`25.2 ms`** | **`2,867.5x`** | `15.3 MB` | `16.7 MB`* | **PASS (`0.00e+00`)** |
| `PHerc0800 B04` (`W12↔W13`) | Trilinear Source-Voxel Set Overlap (`657×1660 × 5`) | `42,751.5 ms` | **`1,059.9 ms`** | **`40.3x`** | `2,348.9 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0800 B04` (`W12↔W13`) | All-Integer-Lag Masked CT NCC (`1,250` evals) | `24,610.4 ms` | **`184.9 ms`** | **`133.1x`** | `42.6 MB` | **`0.06 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0800 B04` (`W12↔W13`) | Triangulated 3D Sheet Area & Interval Arc | `166.0 ms` | **`1.7 ms`** | **`99.7x`** | `151.6 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` (`W24↔W25`) | **`B3-2` Max-Contributor Attribution (`128×256` strip)** | `23,652.8 ms` | **`18.8 ms`** | **`1,259.9x`** | `10.8 MB` | `16.7 MB`* | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` (`W24↔W25`) | Trilinear Source-Voxel Set Overlap (`657×4077 × 5`) | `79,845.3 ms` | **`1,954.7 ms`** | **`40.9x`** | `4,065.6 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` (`W24↔W25`) | All-Integer-Lag Masked CT NCC (`1,250` evals) | `43,828.6 ms` | **`448.3 ms`** | **`97.8x`** | `73.7 MB` | **`0.06 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` (`W24↔W25`) | Triangulated 3D Sheet Area & Interval Arc | `404.5 ms` | **`2.1 ms`** | **`195.5x`** | `372.3 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |

*\*`16.7 MB` Python traced RAM in `B3-2` Rust reflects the `float32 -> float64` contiguous array staging of `pred_stack` (`128×256×17`) before entering Rust; inside Rust, per-pixel trilinear tracing uses zero heap allocations. On full-height `657 × 1024` real-wrap strips (`672,768` / `532,855` active pixels), `B3-2` Rust completes in **`446.8 ms`** / **`424.1 ms`**.*

- **Next Rust Candidates (Only if Real-CT Profiling Justifies):** `A2-M2` greedy minimax corridor solver (`3.52 s` synthetic) and `C2` multi-threshold skeleton/morphology (`2.70 s` synthetic) — keep in canonical Python until local `0-CU` real-CT development profiling shows whether they become material bottlenecks compared to CT Zarr I/O and neural inference.

---

## 4. Recommended Next Decision Gate
1. **Option A (Recommended — Local `0-CU` Real-CT Development Pilot on Cached Wave-10 Wraps + Ada Audit Pack):** Run `B1-2 (culled) + B2-2 + B3-2 (Rust) + B4-2 + D1-2 + D2-2` and `A3-M1 + C1-M2 (physical step)` locally at **`0.00 CU`** across our cached Wave-10 development replays (`PHerc0800 B04` 14 wraps & `PHerc0813 B02` 27 wraps) — testing the kill criteria in 10A §8 (real-CT registration identifiability rate, real `B3-2` max-contributor overlap vs proximity, and `D2-2` dual-face review budget utilization) before spending a single cloud Compute Unit — and bundle those real-CT dev numbers into a crisp sign-off packet for Ada.
2. **Option B (Ada Sign-Off First):** Send Ada this Round-10 `B → A → D → C` audit + Rust benchmark report right now before executing the local real-CT development pilot.
