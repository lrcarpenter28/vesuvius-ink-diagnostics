# Round `10.12` Gate 0 — External-Flank & Bounded-Footprint Feasibility Summary (`0.00 CU`)

- **Generated (UTC):** `2026-12-26T06:27:00Z`
- **Elapsed:** `0.03 s` · **Synthetic volume draws:** `0` · **Colab CU:** `0.00`
- **Reserved roots:** `1069600|10696124`, `1069700|10697006`, `1070000`, `1080000` strictly **UNTOUCHED**.

## 1. Deterministic V2 Layout Audit (`40` Layouts = `24` Non-Parallel + `16` Parallel)

- **Exact Ada Note `021` reproduction:** `22/24` non-parallel two-window failures (`0/12` pass at `9.362 um`); single-window `d=0` padded survival `118–214` px (`24/24 >= 100`).

| Policy (`0` Raw Overlap: Flank / Target / Proposal / A∩B) | All `40` (`>=1` flank) | All `40` (`2` flanks) | Non-Par `24` (`>=1` flank) | Non-Par `24` (`2` flanks) | Non-Par Target px | Non-Par Flank px |
|---|---:|---:|---:|---:|---:|---:|
| `ext_iir_all5` | `40/40` | `32/40` | `24/24` | `16/24` | `118–214` | `0–600` |
| `ext_keys_all5` | `40/40` | `32/40` | `24/24` | `16/24` | `118–214` | `0–600` |
| `ext_keys_outward4` | `40/40` | `40/40` | `24/24` | `24/24` | `276–384` | `420–600` |
| `ext_keys_far3` | `40/40` | `40/40` | `24/24` | `24/24` | `276–384` | `420–600` |

## 2. Real-CT Geometry-Only Flank & Target Policies (`PHerc0800_B04` + `PHerc0813_B02`)

- **Historical `M0` blanket midplane rule (Round `10.10`):** `0/50` (`30` source two-sided -> `26` `ov_ab > 0`, `4` `dst_tissue < 75%`, `20` `no_two_sided_prop_flanks`).
- **Independent embargoed public sites (`>= 256 px` separation):** `{'PHerc0800_B04': 24, 'PHerc0813_B02': 24}`

### Historical Passes
| Policy | Evaluated | `>= 1` Flank + Target | `2` Flanks + Target | Median Clearance (vx) | Top Failure Reasons |
|---|---:|---:|---:|---:|---|
| `M1_midplane_per_px` | `50` | `25` (`0.5`) | `23` (`0.46`) | `3.679` | `target:A_TISSUE_OR_SHARD_LT75:20, target:B_TISSUE_OR_SIDE_LT75:4, target:SHARED_VOXEL_EXCLUSION_LT_MIN_PX:1` |
| `M2_outward_cleared_ge2` | `50` | `26` (`0.52`) | `24` (`0.48`) | `3.679` | `target:A_TISSUE_OR_SHARD_LT75:20, target:B_TISSUE_OR_SIDE_LT75:4` |
| `M3_far_outward_cleared_ge2` | `50` | `13` (`0.26`) | `13` (`0.26`) | `3.679` | `target:A_TISSUE_OR_SHARD_LT75:20, target:B_TISSUE_OR_SIDE_LT75:4, target:CLEARANCE_LT_MIN_PX:13` |

### Independent Spatially-Embargoed Public Sites
| Policy | Evaluated | `>= 1` Flank + Target | `2` Flanks + Target | Median Clearance (vx) | Top Failure Reasons |
|---|---:|---:|---:|---:|---|
| `M1_midplane_per_px` | `48` | `30` (`0.625`) | `19` (`0.3958`) | `7.667` | `flank:OOB:1, target:A_TISSUE_OR_SHARD_LT75:12, target:B_TISSUE_OR_SIDE_LT75:5` |
| `M2_outward_cleared_ge2` | `48` | `30` (`0.625`) | `20` (`0.4167`) | `7.667` | `flank:OOB:1, target:A_TISSUE_OR_SHARD_LT75:12, target:B_TISSUE_OR_SIDE_LT75:5` |
| `M3_far_outward_cleared_ge2` | `48` | `29` (`0.6042`) | `19` (`0.3958`) | `7.667` | `flank:OOB:1, target:A_TISSUE_OR_SHARD_LT75:12, target:B_TISSUE_OR_SIDE_LT75:5` |
