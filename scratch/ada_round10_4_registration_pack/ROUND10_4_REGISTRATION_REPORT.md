# Round 10.4 — Flank-Only Path Parity, Full-Context Reserves & Borrowed-Context Risk

- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `2360.6 s` · **Peak RSS:** `4807.8 MiB`
- **Global fit/reserve invariants (`137/137` sides):** max shared voxels=`0`, max out-of-frame pts=`0`.
- **Exact sinusoidal contraction bound (`24` warps):** max `L_∞` row sum=`0.069672 < 0.205 < 1.0` (`53,826/54,038` observable px, max resid `9.976e-12 px`).

## 1. 24 Real-CT Known Warps Across All 3 Paths (Subpixel Local Check)
| Path :: Arm | Med Err | Early Ref | Wrong (Abs / Cau / Cen / Kept) | Correct (Abs / Blk / Cen / Kept) |
|---|---:|---:|---|---|
| `full_patch_reference::Raw_CT` | 14.6809 µm | 0 | 0 / 2 / 0 / 0 | 0 / 0 / 0 / 22 |
| `full_patch_reference::MaskNorm_DoG` | 14.8761 µm | 0 | 0 / 2 / 0 / 0 | 0 / 0 / 0 / 22 |
| `strict_target_only_flank::Raw_CT` | 17.9667 µm | 0 | 0 / 2 / 0 / 1 | 0 / 2 / 0 / 19 |
| `strict_target_only_flank::MaskNorm_DoG` | 19.5104 µm | 0 | 2 / 0 / 0 / 1 | 3 / 2 / 0 / 16 |
| `full_context_buffered_flank::MaskNorm_DoG` | 20.6131 µm | 0 | 0 / 3 / 0 / 0 | 0 / 2 / 0 / 19 |
| `full_context_buffered_flank::Raw_CT_on_same_context_masks` | 20.3293 µm | 0 | 0 / 3 / 0 / 0 | 0 / 2 / 0 / 19 |
| `full_context_buffered_flank::Raw_CT_at_same_DoG_proposal` | 20.6131 µm | 0 | 0 / 3 / 0 / 0 | 0 / 2 / 0 / 19 |

## 2. Real-CT 137-Side Target Measurability & Outcomes (`Strict` vs `Full-Context`)
| Band | Path :: Arm | Pass | Meas ≥64 | Filt <64 | Edge Pk | Agree (Both Nb) | Contra | Weak | Cens Edge |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `PHerc0800_B04` | `strict::Raw_CT` | 15 | 15 | 0 | 0 | 10 (4) | 4 | 1 | 0 |
| `PHerc0800_B04` | `strict::MaskNorm_DoG` | 24 | 23 | 1 | 4 | 12 (2) | 4 | 7 | 0 |
| `PHerc0800_B04` | `full::MaskNorm_DoG` | 22 | 22 | 0 | 3 | 13 (4) | 4 | 5 | 0 |
| `PHerc0800_B04` | `full::Raw_CT_on_same_context_masks` | 14 | 14 | 0 | 0 | 9 (4) | 5 | 0 | 0 |
| `PHerc0800_B04` | `full::Raw_CT_at_same_DoG_proposal` | 22 | 22 | 0 | 3 | 12 (4) | 5 | 5 | 0 |
| `PHerc0813_B02` | `strict::Raw_CT` | 27 | 27 | 0 | 1 | 6 (0) | 20 | 1 | 0 |
| `PHerc0813_B02` | `strict::MaskNorm_DoG` | 36 | 18 | 18 | 5 | 2 (0) | 11 | 5 | 0 |
| `PHerc0813_B02` | `full::MaskNorm_DoG` | 28 | 27 | 1 | 2 | 6 (0) | 16 | 5 | 0 |
| `PHerc0813_B02` | `full::Raw_CT_on_same_context_masks` | 22 | 22 | 0 | 1 | 4 (0) | 16 | 2 | 0 |
| `PHerc0813_B02` | `full::Raw_CT_at_same_DoG_proposal` | 28 | 27 | 1 | 4 | 5 (0) | 16 | 6 | 0 |

## 3. Borrowed-Context Unrelated Target (`224×224`, Seed 42104, Subpixel False-Accept %)
| Target Size | Strict DoG (Match Ctx) | Full-Ctx DoG (Match Ctx) | Full-Ctx Raw@DoG (Match Ctx) | Full-Ctx DoG (Unrel Ctx) |
|---|---:|---:|---:|---:|
| `14×14` | 0/32 (0.0%) | 2/32 (6.2%) | 0/32 (0.0%) | 2/32 (6.2%) |
| `24×24` | 2/32 (6.2%) | 2/32 (6.2%) | 2/32 (6.2%) | 1/32 (3.1%) |
