# Round 10.2 Track 1 — Two-Direction `B2`, Pre-Split Transfer, Local Warp & `B1` Common Bins

- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `776.4 s` · **Peak RSS:** `4719.71 MiB`
- **Discordant `DoG+Distinct` cases (fwd pass, native rev fail):** `6`.

## 1. Two-Direction Native Decisions & Component Round-Trips
| Band | Arm | Fwd Pass | 2-Dir Pass | 2-Dir Rej % | Both Sides 2-Dir | Med Comp Med (µm) | Comp p95 >40 µm (fwd) |
|---|---|---:|---:|---:|---:|---:|---:|
| `PHerc0800_B04` | `Raw_CT+Distinct_Outside_Lobe` | 17/67 | 15/67 | 77.6% | 6 | 10.9023 | 6 |
| `PHerc0800_B04` | `MaskNorm_DoG+Distinct_Outside_Lobe` | 25/67 | 22/67 | 67.2% | 7 | 10.8607 | 6 |
| `PHerc0813_B02` | `Raw_CT+Distinct_Outside_Lobe` | 30/70 | 29/70 | 58.6% | 12 | 16.6965 | 15 |
| `PHerc0813_B02` | `MaskNorm_DoG+Distinct_Outside_Lobe` | 42/70 | 39/70 | 44.3% | 16 | 17.1638 | 23 |

## 2. Pre-Split Zero-Shared-Footprint Transfer (`DoG`, Stratified)
- **`PHerc0800_B04`**: max shared vox A=`0`, B=`0`, min sep A=`123.413 µm` | 2-dir pass med reserved ZNCC=`0.4567` (`n=22`), 2-dir rej=`0.0254` (`n=45`).
- **`PHerc0813_B02`**: max shared vox A=`0`, B=`0`, min sep A=`155.535 µm` | 2-dir pass med reserved ZNCC=`0.4619` (`n=39`), 2-dir rej=`0.1424` (`n=31`).

## 3. Regression Case `PHerc0800_B04_w12_cc0034`
```json
{
  "plus_side": {
    "dog_fwd_id": true,
    "dog_rev_id": true,
    "dog_two_dir_id": true,
    "dog_rev_reasons": [],
    "presplit_dog_reserved_zncc": 0.010232,
    "presplit_shared_a": 0,
    "presplit_shared_b": 0
  },
  "minus_side": {
    "dog_fwd_id": true,
    "dog_rev_id": false,
    "dog_two_dir_id": false,
    "dog_rev_reasons": [
      "broad_flat_peak"
    ],
    "presplit_dog_reserved_zncc": -0.105336,
    "presplit_shared_a": 0,
    "presplit_shared_b": 0
  }
}
```

## 4. Real-CT Known Local-Distortion Landmark Test
- `Raw+Lobe`: accept=`1.0`, med err=`14.3476 µm`
- `DoG+Lobe`: accept=`1.0`, med err=`14.4269 µm`
