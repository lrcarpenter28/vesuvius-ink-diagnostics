# Round 10.3 — Exact Truth, 0-Shared Fit-Only Splits, Target Locality & Normalized `B1`

- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `1520.4 s` · **Peak RSS:** `4226.46 MiB`
- **Global invariants across `137/137` indexed sides:** max shared strip voxels=`0`, max shared locality voxels=`0`, max out-of-frame points=`0`.

## 1. Exact Inverse-Warp Benchmark (`y - d(y) = x`, `n=24`, `53,826/54,038` observable px)
- Max inverse residual: `9.976e-12 px`; max reference shift change: `5.0981 µm`.
| Method | Orig Med | Exact Med | Med >25 µm | p95 >25 µm | Wrong Kept (Patch / Int / Sub) |
|---|---:|---:|---:|---:|---|
| `Raw_CT+Distinct_Outside_Lobe` | 14.3476 µm | 14.681 µm | 2/24 | 3/24 | 2/24 · 2/24 · 0/22 |
| `MaskNorm_DoG+Distinct_Outside_Lobe` | 14.4269 µm | 14.876 µm | 2/24 | 3/24 | 2/24 · 1/23 · 0/22 |

## 2. Seed-42102 Paired Boundary Stress (`256` correlated conditions/method)
| Target-Flank Δ | Raw Int (WK / CB) | Raw Sub (WK / CB) | DoG Int (WK / CB) | DoG Sub (WK / CB) |
|---|---:|---:|---:|---:|
| `0um` | 0/0 · 0/64 | 0/0 · 0/64 | 0/0 · 0/64 | 0/0 · 0/64 |
| `20um` | 0/0 · 2/64 | 0/0 · 1/64 | 0/0 · 1/64 | 0/0 · 0/64 |
| `28um` | 6/64 · 0/0 | 0/64 · 0/0 | 7/44 · 11/20 | 4/44 · 5/20 |
| `40um` | 0/64 · 0/0 | 0/64 · 0/0 | 0/64 · 0/0 | 0/64 · 0/0 |

## 3. Full-Patch Coverage & Dual-Denominator Cycles (`Raw` vs `DoG`, Distinct)
| Band | Arm | Fwd Pass | 2-Dir Pass | Both Sides | Pairs | Cycle (Fwd denom) | Cycle (2-Dir denom) |
|---|---|---:|---:|---:|---:|---|---|
| `PHerc0800_B04` | `Raw_CT+Distinct_Outside_Lobe` | 17/67 | 15/67 | 6 | 7 | 10.9023 µm (6/17 >40) | 10.9023 µm (6/15 >40) |
| `PHerc0800_B04` | `MaskNorm_DoG+Distinct_Outside_Lobe` | 25/67 | 22/67 | 7 | 8 | 10.8607 µm (6/25 >40) | 10.6681 µm (4/22 >40) |
| `PHerc0813_B02` | `Raw_CT+Distinct_Outside_Lobe` | 30/70 | 29/70 | 12 | 18 | 16.6965 µm (15/30 >40) | 16.4072 µm (14/29 >40) |
| `PHerc0813_B02` | `MaskNorm_DoG+Distinct_Outside_Lobe` | 42/70 | 39/70 | 16 | 23 | 17.1638 µm (23/42 >40) | 16.9225 µm (20/39 >40) |

## 4. Repaired 0-Shared Fit-Only Strip Transfer (`DoG`)
| Band | Fit Pass | Full→Fit (P→P / P→F / F→P / F→F) | Med Res ZNCC | Target Raw>0 | Target Joint≥64 | Target Cycle Avail |
|---|---:|---|---:|---:|---:|---:|
| `PHerc0800_B04` | 24/67 | 18 / 4 / 6 / 39 | 0.4198 | 10 | 7 | 10/24 |
| `PHerc0813_B02` | 37/70 | 34 / 5 / 3 / 28 | 0.458 | 4 | 2 | 4/37 |

## 5. Target-Locality 0-Shared Flank-Only Test (`Raw` & `DoG`)
| Band | Arm | Flank Pass | Target Raw>0 | Target Joint≥16 | Target Joint≥64 | Med Target ZNCC (≥64) |
|---|---|---:|---:|---:|---:|---:|
| `PHerc0800_B04` | `Raw_CT+Distinct_Outside_Lobe` | 15/67 | 15 | 15 | 15 | 0.4031 |
| `PHerc0800_B04` | `MaskNorm_DoG+Distinct_Outside_Lobe` | 24/67 | 24 | 23 | 23 | 0.3565 |
| `PHerc0813_B02` | `Raw_CT+Distinct_Outside_Lobe` | 27/70 | 27 | 27 | 27 | 0.3946 |
| `PHerc0813_B02` | `MaskNorm_DoG+Distinct_Outside_Lobe` | 36/70 | 36 | 22 | 18 | 0.3734 |

## 6. Handedness-Normalized `B1` Signed Area Ratio (`±1e-8`)
| Band & Clipping | Negative | Near Zero | Positive |
|---|---:|---:|---:|
| `PHerc0800_B04` clipped | 26464 | 14629 | 46545 |
| `PHerc0800_B04` other | 6393 | 1 | 202175 |
| `PHerc0813_B02` clipped | 4659 | 451 | 9225 |
| `PHerc0813_B02` other | 2580 | 0 | 148363 |

## 7. Companion Hygiene Addendum
- **Full 5-invariant `D` shuffle check (`10` perms, `240/360/480 s` per-band & pooled):** `invariant=True`, `mismatches=0`.
- **3D Euclidean midpoint `35 µm` halo (`10` verified sides):** nominal vs integrated two-tangent Jacobian physical areas recorded in `round10_3_registration_summary.json`.
