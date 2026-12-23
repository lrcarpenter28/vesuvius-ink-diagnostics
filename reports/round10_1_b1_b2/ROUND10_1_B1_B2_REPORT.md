# Round 10.1 Track 1 — Isolated `B1` Controls & `B2` `2 × 2` Tournament

- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `1574.6 s` · **Peak RSS:** `4702.44 MiB`
- **Isolation:** Zero `B3`, `B4`, `C`, `D`, `A3`, or `A4` couplings. Frozen `v2` snapshot untouched.
- **`Ref_0` Replay Parity vs Frozen `v2`:** `144/144` exact matches (`0` mismatches).

## 1. Synthetic `96`-Pair `B2` Ground-Truth Benchmark (`seed=42`)

| Arm | Correct Pos | Accepted-Wrong | Null FA | Periodic FA | Hard-Neg FA | Edge-Trunc FA | Med Err (µm) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Raw_CT+Legacy_3px` | 23/52 (44.2%) | 0 (0.0%) | 0/44 | 0 | 0 | 0 | 0.6936 | PASS |
| `Raw_CT+Distinct_Outside_Lobe` | 23/52 (44.2%) | 0 (0.0%) | 0/44 | 0 | 0 | 0 | 0.6936 | PASS |
| `MaskNorm_DoG+Legacy_3px` | 52/52 (100.0%) | 0 (0.0%) | 0/44 | 0 | 0 | 0 | 0.3496 | PASS |
| `MaskNorm_DoG+Distinct_Outside_Lobe` | 52/52 (100.0%) | 0 (0.0%) | 0/44 | 0 | 0 | 0 | 0.3496 | PASS |

## 2. Real-CT Reference Transition Table (`Ref_0 -> Ref_1 -> Ref_2`)

| Band | Indexed | Ref_0 Pass | Ref_1 Pass | Ref_2 Pass | 0→1 Lost | 1→2 Lost | NN-Diag Hits | `±1.5` Clip | Fresh Obs Lost % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0800_B04` | 67/72 | 5 | 5 | 4 | 0 | 1 | 0 | 1383552 | 0.000% |
| `PHerc0813_B02` | 70/72 | 5 | 5 | 9 | 0 | 0 | 53 | 541338 | 0.013% |

## 3. Frozen `Ref_2` Real-CT `2 × 2` Tournament & Native 3D Cycle

### `PHerc0800_B04` (`67` indexed sides, `5` unindexed)
| Arm | Passing Sides | Rejection % | Targets | Unordered Pairs | Med Margin | Med Cycle (µm) |
|---|---:|---:|---:|---:|---:|---:|
| `Raw_CT+Legacy_3px` | 4/67 | 94.0% | 4 | 4 | 0.0105 | 11.4271 |
| `Raw_CT+Distinct_Outside_Lobe` | 17/67 | 74.6% | 11 | 8 | 0.0681 | 11.4271 |
| `MaskNorm_DoG+Legacy_3px` | 10/67 | 85.1% | 7 | 7 | 0.0178 | 8.2408 |
| `MaskNorm_DoG+Distinct_Outside_Lobe` | 25/67 | 62.7% | 16 | 8 | 0.0844 | 8.2408 |
- Native `A→B→A` 3D Cycle median error: Raw=`33.4763 µm`, DoG=`26.7014 µm`. Disjoint withheld-moat ZNCC: Raw=`0.1955` (`n=67`), DoG=`0.1565` (`n=67`).
- Real-CT `B1` medians (`n=67`): Nearest coll=`0.5278` / FB=`19.4281 µm`; Local metric coll=`0.4363` / FB=`16.809 µm` / AR=`0.9872`; Continuous tri coll=`0.4055` / FB=`18.0391 µm` / AR=`0.9801`.

### `PHerc0813_B02` (`70` indexed sides, `2` unindexed)
| Arm | Passing Sides | Rejection % | Targets | Unordered Pairs | Med Margin | Med Cycle (µm) |
|---|---:|---:|---:|---:|---:|---:|
| `Raw_CT+Legacy_3px` | 9/70 | 87.1% | 6 | 6 | 0.0127 | 6.6129 |
| `Raw_CT+Distinct_Outside_Lobe` | 30/70 | 57.1% | 18 | 18 | 0.1816 | 6.6129 |
| `MaskNorm_DoG+Legacy_3px` | 6/70 | 91.4% | 5 | 5 | 0.0219 | 6.5213 |
| `MaskNorm_DoG+Distinct_Outside_Lobe` | 42/70 | 40.0% | 24 | 24 | 0.2092 | 6.5213 |
- Native `A→B→A` 3D Cycle median error: Raw=`20.4451 µm`, DoG=`19.1793 µm`. Disjoint withheld-moat ZNCC: Raw=`0.4222` (`n=70`), DoG=`0.3476` (`n=70`).
- Real-CT `B1` medians (`n=70`): Nearest coll=`0.5278` / FB=`17.7304 µm`; Local metric coll=`0.4183` / FB=`15.067 µm` / AR=`0.9844`; Continuous tri coll=`0.4124` / FB=`15.9859 µm` / AR=`0.9654`.

## 4. `P 1115` Centroid Pre-Screen Audit (`6` components/band)
- Total missed tracks across `12` components: `7`.
