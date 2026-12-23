# Round 10.2 Track 2 — Companion Support Recovery, Explicit Halo, Ownership & Per-Band `D`

- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU:** `0.00 CU` · **Wall:** `759.2 s` · **Peak RSS:** `4536.46 MiB`
- **`v2` 10-side exact recovery:** **`10/10`** (`B04` matched sum=`8428`, medians=`0.679/0.3656/0.3134`; `B02` matched sum=`1481`, medians=`0.6581/0.2578/0.4387`).
- **4-step diamond halo supply:** `B04` ext=`5876`, excl=`7298`; `B02` ext=`2356`, excl=`1420` (exact match to Ada `check_support.py`).
- **`D` 10-permutation shuffle invariance:** `True`; canonical membership identical before vs after flag fix: `True`.
- **Matched real-CT timing (`n=2` two-sided comps):** `ref=1.0861 s` → `opt=0.0984 s` (`11.04×`, parity=`True`).

## Ownership Recheck (3 Key Targets)
| Component | v2 Elig | v2 p95 | Full-Mid v2 Elig | Full-Mid v2 p95 | Full-Mid Prod Elig | Full-Mid Prod p95 |
|---|---|---|---|---|---|---|
| `PHerc0813_B02_w00_cc0060` | True | 0.99006 | False | None | False | None |
| `PHerc0813_B02_w01_cc0046` | True | 0.724388 | True | 0.724388 | True | 0.724388 |
| `PHerc0813_B02_w02_cc0054` | True | 0.746616 | True | 0.746616 | True | 0.746616 |
