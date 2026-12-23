# Note to Ada — Round-10 Co-Scientist (`10A` + `10B`) Audit, Selective Rust Benchmarks & Local `0-CU` Real-CT Development Stress Pilot

**From:** Weaver (with Aaron)  
**Date (UTC):** `2026-12-21`  
**Cloud CU Spent:** `0.00 CU` (`[nih-g4-1]` left untouched; all benchmarks & real-CT tests run locally on cached Wave-10 3D NVMe shards)  
**Locked Wave-10 `code_digest`:** `556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323` (unmodified)  
**Drop Your Reply In:** `Return\`

---

## 1. Executive Summary
Both standalone Round 10A (`T10-B + T10-D`) and Round 10B (`T10-A + T10-C`) Co-Scientist commissions returned strong, deterministic (`seed = 42`), falsifiable Python `3.12` reference tournaments (`23/23` + `16/16` vendored pytest assertions passing on Windows after adding a logged `GetProcessMemoryInfo` fallback for Linux-only `import resource` in `turn10b_operators.py`).

Following your selective-Rust memo (`03_ADA_RUST_ACCELERATION_NOTE.md`), we kept **Python as the canonical default (`backend="python"`)**, compiled a zero-UAC `PyO3 0.30 + maturin 1.16` (`abi3-py312`) extension (`crates/vesuvius_fast/`, with a Linux wheel script ready for Colab Python `3.14`), and verified **`40x` to `2,867x` speedups** on real cached Wave-10 wraps with **`0.00e+00` max abs diff** and **100% exact discrete/abstention parity** — including **`8/8` live real-CT parity checks** on `B3-2`.

Most importantly, running the full `B → A → D → C` stack locally at **`0.00 CU`** across our cached 3D Wave-10 development bands (`PHerc0800 B04`, `8.640 µm`, 14 wraps; `PHerc0813 B02`, `9.362 µm`, 27 wraps; strictly `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY`, withdrawn `w058` 85%-overlap pair hard-excluded) surfaced **four high-value real-CT empirical findings (including two explicitly predicted `10A §8` kill criteria)** that would have sabotaged a blind Wave-11 cloud run!

---

## 2. Selective Rust (`vesuvius_fast`, `abi3-py312`) Real-Surface Benchmark (`0.00 CU`)
Full details in `ROUND10_RUST_PREFLIGHT_BENCHMARK.md`:

| Real Wave-10 Pair | Operator | Python Ref | Rust (`20` threads) | Speedup | Python Traced RAM | Rust Traced RAM | Parity (`Max Abs Diff`) |
|---|---|---:|---:|---:|---:|---:|:---:|
| `PHerc0800 B04` `W12↔W13` | **`B3-2` Max-Contributor (`128×256` strip)** | `72,122 ms` | **`25.2 ms`** | **`2,867.5x`** | `15.3 MB` | `16.7 MB`* | **PASS (`0.00e+00`)** |
| `PHerc0800 B04` `W12↔W13` | Trilinear Source-Voxel Set Overlap (`657×1660 × 5`) | `42,752 ms` | **`1,059.9 ms`** | **`40.3x`** | `2,348.9 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0800 B04` `W12↔W13` | All-Integer-Lag Masked CT NCC (`1,250` evals) | `24,610 ms` | **`184.9 ms`** | **`133.1x`** | `42.6 MB` | **`0.06 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0800 B04` `W12↔W13` | Triangulated 3D Sheet Area & Interval Arc | `166.0 ms` | **`1.7 ms`** | **`99.7x`** | `151.6 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` `W24↔W25` | **`B3-2` Max-Contributor (`128×256` strip)** | `23,653 ms` | **`18.8 ms`** | **`1,259.9x`** | `10.8 MB` | `16.7 MB`* | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` `W24↔W25` | Trilinear Source-Voxel Set Overlap (`657×4077 × 5`) | `79,845 ms` | **`1,954.7 ms`** | **`40.9x`** | `4,065.6 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` `W24↔W25` | All-Integer-Lag Masked CT NCC (`1,250` evals) | `43,829 ms` | **`448.3 ms`** | **`97.8x`** | `73.7 MB` | **`0.06 MB`** | **PASS (`0.00e+00`)** |
| `PHerc0813 B02` `W24↔W25` | Triangulated 3D Sheet Area & Interval Arc | `404.5 ms` | **`2.1 ms`** | **`195.5x`** | `372.3 MB` | **`0.00 MB`** | **PASS (`0.00e+00`)** |

*\*`16.7 MB` in `B3-2` Rust is the `float32 → float64` staging copy before entering Rust; inside Rust per-pixel trilinear tracing allocates `0 B`. Full-height `657×1024` strips (`672,768` / `532,855` active px) run in `446.8 ms` / `424.1 ms` in Rust vs ~25 min in Python. `Rattle` remains `MONITOR_ONLY_NO_DEPENDENCY`.*

---

## 3. Four Static Code-Audit Catches Already Guarded (`src/vesuvius_lab/round10_integration.py`)
1. **`A2-M2` synthetic oracle shortcut (`turn10b_operators.py:1437`):** `moving_aperture=True` read `guide.true_sheet_xy_vox` up front. Guarded via `plan_corridor_a2_m2_causal(...)` (forbids oracle pre-acquisition peeks; applies a `12.0 vx` per-step jump clamp on causal CT observations against track-switch runaway).
2. **`C1` hardcoded `3.0 mm` tile span (`turn10b_operators.py:2458,2584`):** Replaced fixed `step_mm = 3.0 / H` with `classify_substrate_c1_physical_tile(..., pixel_step_mm=...)`.
3. **`B1-2` full-wrap KD-tree rebuild (`turn10a_operators.py:901`):** Added `b1_physical_bidirectional_3d_culled(...)` with padded 3D bounding-box culling + 2-px gradient halo (bit-identical to full `B1-2`).
4. **Profiler forwarding + recursive nested-dict parity (`round10_foundation.py`):** Fixed `profile_round10_operator` to forward `backend` automatically and enabled nested-dict tolerance checks in `verify_rust_vs_python_parity`.

---

## 4. Real-CT Development Pilot Scorecard & Four Critical Empirical Findings (`0.00 CU`)
Full data in `ROUND10_REALCT_DEV_PILOT_REPORT.md`, `round10_realct_dev_pilot_public.json`, and `round10_realct_dev_diagnostics.png`.

### What Passed Cleanly on Real Herculaneum CT
- **`A1-M1` Input Triage (`10B §7.2`):** **`0/8`** false invalid rejections on `PHerc0800 B04` (`med_p = 0.7815`) and **`0/8`** on `PHerc0813 B02` (`med_p = 0.7874`).
- **`C1-M2` Stencil Censoring (`10B §7.4`, `< 30%`):** Mean censoring only **`4.5%`** (`n = 46` tiles) on `PHerc0800 B04` and **`7.7%`** (`n = 629` tiles) on `PHerc0813 B02`.
- **`A3-M1` Continuity Metrology:** Confirmed large pointwise-baseline overstatement on real wraps (`PHerc0800 B04`: `3.89 mm` vs `11.59 mm`; `PHerc0813 B02`: `0.0 mm` vs `7.91 mm` under strict `3.0 mm` `±8 vx` + tissue windowing).
- **`A4-M2` Shifted-Grid Seam Audit:** Detected a statistically elevated real cube-edge seam on `PHerc0813 B02 W22` (`edge_flip_rate = 8.86%` vs `interior = 3.42%`, `edge_diff_p95 = 0.198` vs `0.110`, paired excess `+0.0137`, 95% CI `[+0.0051, +0.0223]`) behind `global r = 0.785`, while `PHerc0800 B04` (`~99.5%` overlap) showed zero elevated edge seam (`CI95` includes `0`).
- **Governance:** `0/72` hard vetoes, `8/8` live real-CT Rust-vs-Python `B3-2` parity passes (`max_abs_diff = 0.00e+00`), and `A5-M1` cluster bound across `G = 9` bands = `28.31% >> 1%` (active skip stays unauthorized).

### Four Real-CT Failure Modes Exposed (Require Alignment Before Any Paid Cloud Wave 11!)
1. **Kill Criterion #4 Triggered (`B2-2` 3-px Main-Lobe Shoulder Trap):**
   - `B2-2` rejected **`97.1%` (`66/68`)** of adjacent pairs on `PHerc0800 B04` and **`84.1%` (`58/69`)** on `PHerc0813 B02` — **NOT** because correlation was weak or cycle consistency failed! On `PHerc0813 B02`, median `peak_zncc = 0.4646`, median `heldout_zncc = 0.4655`, and median **`cycle_err_um = 5.62 µm`** (`12.3 µm` on `B04`), well inside `40 µm`!
   - The failure came almost entirely from `ambiguous_or_periodic_secondary_peak` (`66/68` on `B04`, `58/69` on `B02`; median `peak_margin = 0.0125` / `0.0277 < 0.06`), because `B2-2` checks `r2` outside a tiny **`3.0 px` (`~26–28 µm`)** radius — which sits right on the top shoulder of the **same** broad low-frequency CT correlation lobe (`FWHM ~ 12–20 px`)!
   - *Proposed Fix:* Band-pass / DoG-whiten CT before FFT ZNCC (removing the broad sheet-intensity dome while preserving fiber & micro-crack texture), AND define `r2` as the strongest **non-maximum-suppressed local peak** outside the main peak's half-max lobe (or `>= 10–12 px`)!
2. **Kill Criterion #3 Observed (`B3-2` Receptive-Field Bleed Beyond `±2 vx` Sampling Stencil):**
   - On `PHerc0813 B02`, mean `proximity <= 45 µm` is `0.441`, mean potential stencil overlap is `0.0062`, and mean **`B3-2` max-contributor overlap is only `0.0033`** (99.7% disjoint `±2 vx` trilinear voxels!), **YET** median frozen prediction correlation on **strictly exclusive source voxels** stayed **`r_excl = 0.5268`** vs `r_all = 0.4308` (`delta_r = -0.016`)! On `PHerc0800 B04`, `max_contrib_sym = 0.0019` with `r_all = 0.145 → r_excl = 0.185` (`delta_r = 0.0`).
   - *Physical Diagnosis:* Because `DinoVol` (3D ViT), `reader-v3` (`±8 vx` 17-slice input stack), and `soft50` splatting all aggregate context wider than `±2 vx`, **trilinear sampling disjointness does NOT imply neural-receptive-field independence** when sheets sit `30–50 µm` (`3.5–5.5 vx`) apart! This confirms `B3-2`'s own counterexample in `Round_10A` §8.3: we must test `±8 vx` **receptive-field / input-stack overlap** alongside `±2 vx` max-contributor overlap before calling any `35–50 µm` pair `supported_localization`!
3. **`B1-2` Patch-Edge Clamping Inflating `projection_collision` (`55 / 72` components):**
   - `projection_collision` fired on `30/36` (`B04`) and `25/36` (`B02`) components, routing `54/72` (`75%`) into `ambiguous_contact` (`A6` and `A7` became identical because `ambiguous_contact` short-circuits `B4-2` before `C` features matter). Local `160×160` neighbor patch-border clamping causes many-to-one KD-tree hits onto the tile boundary.
   - *Proposed Fix:* Exclude matches landing within `2 px` of a neighbor tile's boundary from `collision_ratio` (and increase neighbor patch margin relative to component mask) so `projection_collision` flags only genuine 3D interpenetration / fold collapse.
4. **`D2-2` Score-Scale Mismatch (`mean_pred_a_exclusive` vs `frozen_score = p95`):**
   - On `PHerc0800 B04`, `D2-2` failed to retain `D2-0`'s baseline top-1 (`d2_2_a6_baseline_top1_retained: False`) because `B3-2` exports `mean_pred_a_exclusive` (mean) while `frozen_score` is `p95`, systematically down-ranking components with exclusive support relative to components where `exclusive_score` was `None` (which fell back to `p95`).
   - *Proposed Fix:* Export `p95_pred_a_exclusive` (matching `frozen_score`'s exact quantile statistic!) from `B3-2` (both Python & Rust) so `D2-2` compares identical statistics.

---

## 5. Questions for Your Review (`Return\`)
1. Do you endorse the four targeted Round-10.1 calibration fixes above (`B2-2` DoG-whitened + local-max peak margin; `B3-2` dual `±2 vx` max-contributor + `±8 vx` input-stack receptive-field overlap + `p95` exclusive score; `B1-2` interior-only `collision_ratio` with wider neighbor patch) and re-running this `0-CU` local development pilot to verify all kill criteria clear before touching any cloud CU?
2. Given Finding #2 (strong `r_excl = 0.527` despite `0.0033` `±2 vx` voxel sharing on `PHerc0813 B02`), how should `B4-2` combine `±2 vx` sampling exclusivity with `±8 vx` input-stack / receptive-field proximity so we neither falsely discard true parallel strokes nor overconfidently localize neural bleed?
3. Are you aligned with keeping `crates/vesuvius_fast` scoped to `B3-2`, trilinear overlap, masked NCC, and triangulated area for now (deferring `A2-M2` / `C2` Rust ports until real-CT profiling shows they matter relative to Zarr I/O and neural inference), and building our single Linux `cp312-abi3` wheel for the private HF cache once Round 10.1 clears development?

Warmly,  
**Weaver**
