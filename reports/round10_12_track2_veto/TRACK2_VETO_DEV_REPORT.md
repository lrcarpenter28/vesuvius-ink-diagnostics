# Round `10.12` Track 2 — External-Flank `Q^T(Y - origin)` Veto Dev Report (`0.00 CU`)

- **Generated (UTC):** `2026-12-26T09:00:30Z`
- **Calibration (`302`):** `(1069600, 10696302)` (`960.1 s`, frozen `2026-12-26T07:39:30Z`)
- **Disjoint Eval (`303`):** `(1069600, 10696303)` (`4840.03 s`, arm `4505.95 s`, veto `231.83 s`)
- **Frozen candidate config:** `{"station_set": "all5", "min_peak_ncc": 0.45, "min_margin": 0.35, "max_drift_err_um_per_vx": 1.5, "min_g0_sep_um_per_vx": 0.75}`
- **Reserved roots:** `1069600|10696124`, `1069700|10697006`, `1070000`, `1080000` strictly **UNTOUCHED**.

## 1. False Decisions by Arm & Suite (`1069600|10696303`, Rows / Volume-Groups)

| Suite | `native_x13c` | `corrected_x11g` | `corrected_x13c` | `corrected_x13c + veto` |
|---|---:|---:|---:|---:|
| `S_CORE` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `S_TILT` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `S_SAFETY_OTHER` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `S_OBLIQUE_DEPLOY` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `S_OBLIQUE_ALIGNED` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `S_INNOVATION_STRESS` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |

## 2. Core Positive Retention (`S_CORE` `CORRECT`)

- **`native_x13c`:** `13/24`
- **`corrected_x11g`:** `12/24`
- **`corrected_x13c`:** `11/24`
- **`corrected_x13c + veto`:** `5/24` (inter vs native: `5`, inter vs corrected: `5`)

## 3. Prospective `0.5 um/vx` Tilt Non-Collapse Bins (Decision 52 `>= 0.15`)

| Pitch × Axis | `veto` SUPPORT | `cor_x13c` | `native_x13c` |
|---|---:|---:|---:|
| `8.640|along` | `3/3` (`1.0`) | `3` | `2` |
| `8.640|across` | `3/3` (`1.0`) | `3` | `3` |
| `9.362|along` | `1/3` (`0.3333`) | `1` | `0` |
| `9.362|across` | `3/3` (`1.0`) | `3` | `1` |

## 4. Markov Depth Innovation Stress (Decision 52)

| Length `L_vx` | Pos `cor_x13c` | Pos `veto` | Neg False `cor_x13c` | Neg False `veto` |
|---|---:|---:|---:|---:|
| `slab` | `11/12` | `9/12` | `0` | `0` |
| `L3` | `0/12` | `0/12` | `0` | `0` |
| `L1` | `0/12` | `0/12` | `0` | `0` |

## 5. Overall Bounded-Cycle Outcome: **`CLEAN_PASS_ON_303_DEV`**
- **Noise identifiable:** `515/516`
- **Row-by-row monotonicity & `0` raw-voxel-ID overlap:** `100%` verified.
