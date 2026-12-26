# Co-Scientist Round 10.12 Intake Audit & Depth-Envelope Mismatch Spot-Check (`0.00 CU`)

- **Compute:** `0.00 CU` local CPU (`109.3 s`, `6` workers, `OMP_NUM_THREADS=1`, `-B` bytecode disabled)
- **Entropy Namespace:** `(1069600, 10696200)` — strictly disjoint from `1070000`, `1080000`, `10697005`, `10697006`, and Gaal's `10696123`/`10696124`.
- **`Return/` Integrity:** `29/29` files byte-identical before & after (`2,256,970` B, manifest SHA-256 `3540233321f10796ab4ba9d31bfec9d950fe00e034f53d96542e7c1e6fe3a801`, `0` `__pycache__`).
- **Co-Scientist Unit Tests (`test_round10_12.py`):** **`7/7` passed**.

## Depth-Envelope Prior-Mismatch Stress Test (`9.362 um/vx`, Correlated `sigma = 0.6 vx`, `n = 60`/cell, `240` `H0` + `120` `H1` per regime)

| Regime (`sig_z_t`, `sig_z_c`) | `H0` False `SUPPORT` (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`, out of `240`) | `H1` Pure Yield (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`) | `H1` Static `s=0.35` Yield (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`) |
|---|---|---|---|
| `E1_nominal_3p2_5p0` | `0` / `0` / `0` / `4` | `1.000` / `0.450` / `0.433` / `0.833` | `0.350` / `0.000` / `0.000` / `0.050` |
| `E2_v2builder_slab_inf_inf` | `0` / `0` / `0` / `2` | `0.000` / `0.950` / `0.883` / `1.000` | `0.000` / `0.417` / `0.200` / `0.567` |
| `E3a_realct_sharp_1p5_1p5` | `115` / `0` / `0` / `0` | `0.917` / `0.000` / `0.000` / `0.000` | `0.567` / `0.000` / `0.000` / `0.000` |
| `E3b_sharper_oblique_3p2_2p0` | `167` / `0` / `0` / `0` | `1.000` / `0.383` / `0.300` / `0.833` | `0.983` / `0.083` / `0.000` / `0.000` |

## Per-Cell Breakdown (`support_counts` out of `60`)

| Regime | Cell | `M4_unmod` | `M4_flat` | `M3_0.50` | `M3_0.65` | `M4` med ms | `M3` med ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `E1_nominal_3p2_5p0` | `H0_s50_g0p5_along` | 0 | 0 | 0 | 0 | 100.8 | 3.9 |
| `E1_nominal_3p2_5p0` | `H0_s50_g1p0_along` | 0 | 0 | 0 | 0 | 101.0 | 3.8 |
| `E1_nominal_3p2_5p0` | `H0_s80_g0p5_along` | 0 | 0 | 0 | 4 | 102.1 | 4.2 |
| `E1_nominal_3p2_5p0` | `H0_s50_g1p0_across` | 0 | 0 | 0 | 0 | 110.4 | 3.7 |
| `E1_nominal_3p2_5p0` | `H1_pure_15um` | 60 | 27 | 26 | 50 | 91.7 | 4.0 |
| `E1_nominal_3p2_5p0` | `H1_static_s35_15um` | 21 | 0 | 0 | 3 | 95.3 | 3.9 |
| `E2_v2builder_slab_inf_inf` | `H0_s50_g0p5_along` | 0 | 0 | 0 | 0 | 115.8 | 4.8 |
| `E2_v2builder_slab_inf_inf` | `H0_s50_g1p0_along` | 0 | 0 | 0 | 0 | 122.0 | 4.7 |
| `E2_v2builder_slab_inf_inf` | `H0_s80_g0p5_along` | 0 | 0 | 0 | 2 | 115.0 | 4.8 |
| `E2_v2builder_slab_inf_inf` | `H0_s50_g1p0_across` | 0 | 0 | 0 | 0 | 126.9 | 5.1 |
| `E2_v2builder_slab_inf_inf` | `H1_pure_15um` | 0 | 57 | 53 | 60 | 108.6 | 4.9 |
| `E2_v2builder_slab_inf_inf` | `H1_static_s35_15um` | 0 | 25 | 12 | 34 | 116.3 | 4.8 |
| `E3a_realct_sharp_1p5_1p5` | `H0_s50_g0p5_along` | 25 | 0 | 0 | 0 | 128.5 | 5.2 |
| `E3a_realct_sharp_1p5_1p5` | `H0_s50_g1p0_along` | 18 | 0 | 0 | 0 | 136.2 | 5.3 |
| `E3a_realct_sharp_1p5_1p5` | `H0_s80_g0p5_along` | 45 | 0 | 0 | 0 | 131.9 | 5.1 |
| `E3a_realct_sharp_1p5_1p5` | `H0_s50_g1p0_across` | 27 | 0 | 0 | 0 | 140.4 | 5.2 |
| `E3a_realct_sharp_1p5_1p5` | `H1_pure_15um` | 55 | 0 | 0 | 0 | 124.0 | 4.7 |
| `E3a_realct_sharp_1p5_1p5` | `H1_static_s35_15um` | 34 | 0 | 0 | 0 | 125.7 | 5.6 |
| `E3b_sharper_oblique_3p2_2p0` | `H0_s50_g0p5_along` | 43 | 0 | 0 | 0 | 115.0 | 4.3 |
| `E3b_sharper_oblique_3p2_2p0` | `H0_s50_g1p0_along` | 33 | 0 | 0 | 0 | 120.7 | 5.1 |
| `E3b_sharper_oblique_3p2_2p0` | `H0_s80_g0p5_along` | 57 | 0 | 0 | 0 | 114.5 | 4.5 |
| `E3b_sharper_oblique_3p2_2p0` | `H0_s50_g1p0_across` | 34 | 0 | 0 | 0 | 119.7 | 4.8 |
| `E3b_sharper_oblique_3p2_2p0` | `H1_pure_15um` | 60 | 23 | 18 | 50 | 104.6 | 4.3 |
| `E3b_sharper_oblique_3p2_2p0` | `H1_static_s35_15um` | 59 | 5 | 0 | 0 | 111.0 | 4.5 |
