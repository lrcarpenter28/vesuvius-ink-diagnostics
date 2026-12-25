# Phase 4 Public 32-Cube GPU Probe: 3D Structure-Tensor Fiber Features & Bounded `<= 3.75 vx` Oblique Envelope

**Date (UTC):** 2026-12-25  
**Scope:** Strictly public labeled scrolls only (`PHerc1447` `8.64 um/vx`, `PHerc0841` `9.366 um/vx`), CT-only, zero neural training, zero weight/threshold edits, zero unread scrolls, zero Wave 11, reserved roots `1070000` / `1080000` untouched, strictly coordinate-free outputs.  
**Hardware & Runtime:** Colab Pro+ **NVIDIA A100-SXM4-80GB** (`PyTorch 2.15.0+cu132`, Python `3.14.11`) · `323.66 s` probe (`9.504 s/cube`, `4.53 GB` peak VRAM) · `15m 13s` end-to-end including bootstrap & staging · **`4.36 CU`** spent (`1201.55 -> 1197.19 CU`; session torn down, `0` active sessions verified).  
**Provenance:**
- Outer control-plane commit: `94bb4dcec38c745e003467cf61bc668cd808cdb0`
- Upstream `ScrollPrize/villa` commit (Colab): `f182f60bde294c50583515b7a1e97e44386af848` (local checkout `431ad96f5dd924a397c47aa257e92afa0ccd26b3`)
- Private HF mirror (`private=True` asserted): `bedraggler/vesuvius-p1-ink-ablation/phase4_3dfiber_oblique_probe`
- Seed: `10696199` (dev/audit namespace; never `1070000` or `1080000`)
- Colab GPU unit tests: **`6/6 passed`** in `4.00 s` (`p4_3dfiber_colab_pytest.txt`)

---

## 1. Exact Reproduction Command

```powershell
uv run python tools/colab_api.py launch --session p4-3dfiber --adopt `
  --script scripts/colab_run_p4_3dfiber_oblique_probe.sh --max-minutes 45 `
  --bootstrap-villa --villa-commit f182f60bde294c50583515b7a1e97e44386af848 `
  --hf-repo bedraggler/vesuvius-p1-ink-ablation `
  --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation `
  --pass-hf-token `
  --upload scratch/p4_3dfiber_bundle.tar.gz:/content/p4_3dfiber_bundle.tar.gz
```

---

## 2. Real-CT Public Adjacent-Wrap Geometry & Envelope Atlas (`32` Cubes, `959` Sheets, `399` Evaluated Pairs)

| Scroll | Pitch (`um/vx`) | Cubes | Extracted Sheets | Adjacent Pairs (Total / Eval) | Median Gap (`um`) | Disjoint Trilinear Frac (`p50`) | CT-vs-Mesh Normal Tilt (`p50` / `p90` / `p95`, deg) | Tilt vs Raw ZNCC `r` | Neg. Ratio Frac (`< -0.25`) | Median `min` Ratio | `s/cube` |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| `PHerc1447` | `8.640` | `16` | `418` | `216 / 191` | `93.28` | `1.000` | `8.11` / `13.83` / `17.00` | `+0.2368` | `45.55%` | `-0.190` | `9.60` |
| `PHerc0841` | `9.366` | `16` | `541` | `280 / 208` | `95.10` | `1.000` | `10.43` / `18.29` / `21.26` | `+0.0903` | `48.56%` | `-0.240` | `9.41` |

### Pooled `5 x 5` Cross-Sheet Median ZNCC on Real Distinct Adjacent Wraps (`raw_ct`, `n = 399` pairs)

| `d_A \ d_B` (`vx`) | `0.00` | `0.75` | `1.75` | `2.75` | `3.75` |
|---|---:|---:|---:|---:|---:|
| **`0.00`** | `0.0997` | `0.0993` | `0.0997` | `0.1067` | `0.0962` |
| **`0.75`** | `0.0994` | `0.0945` | `0.0974` | `0.1031` | `0.1118` |
| **`1.75`** | `0.1010` | `0.0965` | `0.1001` | `0.1097` | `0.1200` |
| **`2.75`** | `0.0995` | `0.0956` | `0.1024` | `0.1133` | `0.1273` |
| **`3.75`** | `0.1026` | `0.1048` | `0.1070` | `0.1259` | `0.1309` |

*(Pooled `p90` ranges `0.2279–0.2775`, rising gently toward `(3.75, 3.75)` as outward rays approach next-adjacent wraps — confirming the `<= 3.75 vx` physical envelope ceiling.)*

---

## 3. Pooled Raw CT vs Multi-Scale 3D Structure-Tensor Features (`n_neg = 399`, `n_pos = 128`)

| Channel | `H0` `ZNCC(0,0)` `p50` / `p95` | `H0` Far-Proj (`>=1.75`) `p50` / `p95` | `H1_real_shift` AUROC (Before / `>=0.75` / `>=1.75`) | `H1_real_shift` FPR@R70 (Before / `>=1.75`) | `H1_shift_on_oblique` AUROC (Before / `>=0.75` / `>=1.75`) | `H1_shift_on_oblique` FPR@R70 (Before / `>=1.75`) |
|---|---|---|---|---|---|---|
| **`raw_ct`** | **`0.0997` / `0.3013`** | **`0.1038` / `0.2405`** | **`1.0000` / `0.2312` / `0.9987`** | **`0.0000` / `0.0000`** | **`1.0000` / `0.1258` / `0.9792`** | **`0.0000` / `0.0201`** |
| `linearity_3d` | `0.1906` / `0.4400` | `0.1482` / `0.3175` | `1.0000` / `0.0117` / `0.3063` | `0.0000` / `0.7845` | `1.0000` / `0.0060` / `0.1175` | `0.0000` / `0.9248` |
| `planarity_3d` | `0.2805` / `0.5567` | `0.2077` / `0.3770` | `1.0000` / `0.0001` / `0.0257` | `0.0000` / `0.9950` | `1.0000` / `0.0000` / `0.0025` | `0.0000` / `1.0000` |
| `coherence_3d` | `0.3035` / `0.5686` | `0.2360` / `0.4116` | `1.0000` / `0.0001` / `0.0076` | `0.0000` / `0.9950` | `0.9978` / `0.0000` / `0.0023` | `0.0050` / `1.0000` |

![Phase 4 Public 32-Cube 3D Fiber-Tensor & 5x5 Oblique Probe](p4_3dfiber_oblique_probe_summary.png)

---

## 4. Key Scientific Takeaways (Directly Informing Round `10.12` & Co-Scientist)

1. **Multi-Scale 3D Structure-Tensor Features (`sigma_int = 2.0, 3.5 vx`) Falsified for Cross-Wrap Isolation:** Isotropic 3D integration over `sigma_int = (2.0, 3.5)` bleeds across wraps and thickens sheet profiles, inflating real distinct-wrap false ZNCC by **`2x–3x`** (`p50 = 0.191–0.303`, `p95 = 0.440–0.569` vs `raw_ct` `p50 = 0.100`, `p95 = 0.301`) and collapsing under far-outward residual projection (`AUROC = 0.0023–0.3063`). Any future fiber-orientation descriptor for cross-sheet matching must stay strictly thin-slab (`sigma_normal <= 0.6 vx`) or purely 2D in-plane.
2. **Exclude `d = 0.75 vx` from Within-Side Residual Projection:** On real Herculaneum papyrus, `d = 0.75 vx` carries massive partial-volume bleed from the midplane sheet itself (`r2_within_a = 0.948` on `PHerc1447`, `0.923` on `PHerc0841`), causing all-outward (`>= 0.75 vx`) projection to wipe out true sheet correspondence (`raw_ct` `AUROC 1.000 -> 0.2312 / 0.1258`). Projecting strictly onto the **far outward stations `d in {1.75, 2.75, 3.75}`** cuts the right tail of real distinct-wrap leakage by **`-20.2%`** (`p95: 0.3013 -> 0.2405`) while retaining **`raw_ct` `AUROC = 0.9987` (`FPR@R70 = 0.0000`)** on `H1_real_shift` and **`AUROC = 0.9792` (`FPR@R70 = 0.0201`)** on `H1_shift_on_oblique`.
3. **Negative Lag-Drop Ratios Are Ubiquitous on Real Distinct Wraps:** `45.6%` (`PHerc1447`) and `48.6%` (`PHerc0841`) of real adjacent wrap pairs exhibit `sym_lag_drop_ratio < -0.25` (median min `-0.190` / `-0.240`), confirming that negative lag-drop ratios are a real-CT baseline phenomenon that Round `10.12` must model explicitly.
4. **CT-vs-Mesh Normal Tilt Is Routinely `8–18 deg` on Real Scrolls:** Local 3D CT structure-tensor normal tilt vs extracted sheet normal sits at median `8.11 deg` (`p95 = 17.00 deg`) on `PHerc1447` (positively correlated with false raw ZNCC, `r = +0.2368`) and `10.43 deg` (`p95 = 21.26 deg`) on `PHerc0841`.
