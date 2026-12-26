# Round `10.12` Track 1 — Deployable Python Measurement Path Calibration (`0.00 CU`)

- **Generated (UTC):** `2026-12-26T06:31:06Z`
- **Dev namespace:** `(1069600, 10696301)` · **Elapsed:** `244.46 s` · **Colab CU:** `0.00`
- **Reserved roots:** `1069600|10696124`, `1069700|10697006`, `1070000`, `1080000` strictly **UNTOUCHED**.

## 1. Study 1A — Independent-Support Stencil-Aware Raw Noise Estimator (`24` Worlds)

| Phase × True Noise | `n` | Identifiable | Correct Kernel | `bg_var_hat / 0.16` Median (Range) |
|---|---:|---:|---:|---|
| `on_centres|white` | `6` | `6` | `6` | `1.0067` (`0.9757–1.0187`) |
| `on_centres|wrapped_gauss_0p6` | `6` | `6` | `6` | `1.0505` (`1.0071–1.0672`) |
| `half_way|white` | `6` | `6` | `6` | `0.99` (`0.9539–1.0387`) |
| `half_way|wrapped_gauss_0p6` | `6` | `6` | `6` | `0.9905` (`0.9201–1.1717`) |

## 2. Study 1B — Stage-6 Profile-Width Admissibility Coverage (`round10_10:768–790`)

| Stratum (`nst | noise | phase | profile`) | `gof_odd` Med | Pass Frac | True `w` Covered | Boundary Lo / Hi |
|---|---:|---:|---:|---:|
| `nst5|white|on_centres|on_0.5` | `1.543` | `1.0` | `0.0` | `0 / 0` |
| `nst5|white|on_centres|off_0.75` | `1.0494` | `1.0` | `1.0` | `0 / 0` |
| `nst5|white|on_centres|on_1.0` | `1.0543` | `1.0` | `1.0` | `0 / 0` |
| `nst5|white|on_centres|step_misspec` | `927.7441` | `0.0` | `None` | `12 / 0` |
| `nst5|white|half_way|on_0.5` | `1.5915` | `1.0` | `0.0` | `0 / 0` |
| `nst5|white|half_way|off_0.75` | `1.0359` | `1.0` | `1.0` | `0 / 0` |
| `nst5|white|half_way|on_1.0` | `1.0422` | `1.0` | `1.0` | `0 / 0` |
| `nst5|white|half_way|step_misspec` | `1158.5838` | `0.0` | `None` | `12 / 0` |
| `nst5|wrapped_gauss_0p6|on_centres|on_0.5` | `1.2379` | `1.0` | `0.0` | `0 / 0` |
| `nst5|wrapped_gauss_0p6|on_centres|off_0.75` | `1.0329` | `1.0` | `1.0` | `0 / 0` |
| `nst5|wrapped_gauss_0p6|on_centres|on_1.0` | `1.0175` | `1.0` | `1.0` | `0 / 0` |
| `nst5|wrapped_gauss_0p6|on_centres|step_misspec` | `862.1966` | `0.0` | `None` | `12 / 0` |
| `nst5|wrapped_gauss_0p6|half_way|on_0.5` | `1.2323` | `1.0` | `0.0` | `0 / 0` |
| `nst5|wrapped_gauss_0p6|half_way|off_0.75` | `1.0606` | `1.0` | `1.0` | `0 / 0` |
| `nst5|wrapped_gauss_0p6|half_way|on_1.0` | `1.0006` | `1.0` | `1.0` | `0 / 0` |
| `nst5|wrapped_gauss_0p6|half_way|step_misspec` | `1026.2704` | `0.0` | `None` | `12 / 0` |
| `nst4|white|on_centres|on_0.5` | `1.6921` | `1.0` | `0.0` | `0 / 0` |
| `nst4|white|on_centres|off_0.75` | `1.0105` | `1.0` | `1.0` | `0 / 0` |
| `nst4|white|on_centres|on_1.0` | `1.0103` | `1.0` | `1.0` | `0 / 0` |
| `nst4|white|on_centres|step_misspec` | `1071.1817` | `0.0` | `None` | `12 / 0` |
| `nst4|white|half_way|on_0.5` | `1.7389` | `1.0` | `0.0` | `0 / 0` |
| `nst4|white|half_way|off_0.75` | `1.0315` | `1.0` | `1.0` | `0 / 0` |
| `nst4|white|half_way|on_1.0` | `1.0336` | `1.0` | `1.0` | `0 / 0` |
| `nst4|white|half_way|step_misspec` | `1318.8447` | `0.0` | `None` | `12 / 0` |

*(All strata recorded in `track1_calibration_results.json`.)*

## 3. Study 1C — Paired 4-Arm Stage-6 Transition Summary (`1069600|10696301`, `F4`, `9.362 um`)

- **Observations attempted:** `32` · **Stage-6 reached:** `32`
- **`native` exits:** `{'PASS': 24, 'EVEN_NONCONSTANT': 5, 'ODD_MODEL_MISMATCH': 3}`
- **`propagation_only` exits:** `{'PASS': 32}`
- **`known_law_diagnostic` exits:** `{'PASS': 32}`
- **`deployable_correction` exits:** `{'PASS': 32}` (noise identifiable: `32/32`)

## 4. Study 1D — `LIVE` Sibling 1/2 Anchor Noise Floor (`round10_10:389`, `round10_11:312`)

| Phase × Noise | Legacy `lam_par` | `v_n_legacy` | `v_n_obs_exact_cen` | `v_n_res_exact_cen` | Legacy / Exact (`obs`) | Legacy / Exact (`res`) |
|---|---:|---:|---:|---:|---:|---:|
| `on_centres|white` | `0.0` | `0.002236` | `0.0013505` | `0.0011732` | `1.6557` | `1.9059` |
| `on_centres|wrapped_gauss_0p6` | `0.85` | `0.007269` | `0.0031771` | `0.0029007` | `2.288` | `2.5059` |
| `half_way|white` | `0.5` | `0.0030887` | `0.0011323` | `0.0010158` | `2.7279` | `3.0406` |
| `half_way|wrapped_gauss_0p6` | `0.85` | `0.007269` | `0.0027832` | `0.0025751` | `2.6118` | `2.8229` |
