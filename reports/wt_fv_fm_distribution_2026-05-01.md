# WT Fv/Fm distribution

Source: `output/database_creation/database.csv` (2026-05-01 run, 153,358 rows × 726 cols).
WT subset = rows with `mutant_ID ∈ {WT, WT CLiP}` and non-null `fv_fm` (n = 24,131 wells).

## Overall

| n | mean | std | min | p5 | p50 | p95 | max |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24,131 | 0.6551 | 0.0273 | 0.3405 | 0.6124 | 0.6549 | 0.6995 | 0.7464 |

## By strain (`mutant_ID`)

| mutant_ID | n | mean | std | min | p5 | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WT      | 13,845 | 0.6409 | 0.0224 | 0.3405 | 0.6065 | 0.6398 | 0.6790 | 0.7428 |
| WT CLiP | 10,286 | 0.6742 | 0.0211 | 0.5571 | 0.6380 | 0.6750 | 0.7072 | 0.7464 |

`WT CLiP` runs ~0.033 above `WT` — different background strain (CC-4533 vs presumed CC-125), not a QC issue.

## By phase

| phase | n | mean | std | min | p5 | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I  |  6,555 | 0.6361 | 0.0214 | 0.4510 | 0.6054 | 0.6344 | 0.6767 | 0.7329 |
| II | 17,576 | 0.6622 | 0.0259 | 0.3405 | 0.6189 | 0.6634 | 0.7025 | 0.7464 |

## By strain × phase

| mutant_ID | phase | n | mean | std | min | p5 | p50 | p95 | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WT      | I  |  6,555 | 0.6361 | 0.0214 | 0.4510 | 0.6054 | 0.6344 | 0.6767 | 0.7329 |
| WT      | II |  7,290 | 0.6453 | 0.0223 | 0.3405 | 0.6090 | 0.6455 | 0.6807 | 0.7428 |
| WT CLiP | II | 10,286 | 0.6742 | 0.0211 | 0.5571 | 0.6380 | 0.6750 | 0.7072 | 0.7464 |

Phase I has no `WT CLiP` entries — the phase-level offset is largely a strain-composition effect.

## By light regime

| light_regime | n | mean | std | min | p5 | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30s-30s     | 2,884 | 0.6608 | 0.0267 | 0.5497 | 0.6184 | 0.6629 | 0.7020 | 0.7428 |
| 1min-1min   | 3,279 | 0.6520 | 0.0272 | 0.5666 | 0.6108 | 0.6510 | 0.6977 | 0.7357 |
| 1min-5min   | 2,437 | 0.6610 | 0.0276 | 0.5592 | 0.6152 | 0.6624 | 0.7053 | 0.7341 |
| 5min-5min   | 2,055 | 0.6703 | 0.0225 | 0.5322 | 0.6355 | 0.6704 | 0.7066 | 0.7328 |
| 10min-10min | 4,822 | 0.6553 | 0.0264 | 0.5332 | 0.6128 | 0.6564 | 0.6963 | 0.7464 |
| 2h-2h       | 2,878 | 0.6503 | 0.0249 | 0.5590 | 0.6137 | 0.6466 | 0.6931 | 0.7294 |
| 20h_ML      | 2,881 | 0.6455 | 0.0288 | 0.5571 | 0.6049 | 0.6403 | 0.6974 | 0.7424 |
| 20h_HL      | 2,895 | 0.6510 | 0.0267 | 0.3405 | 0.6094 | 0.6509 | 0.6927 | 0.7371 |

Regime means span 0.645 (`20h_ML`) to 0.670 (`5min-5min`) — small but systematic.

## Implications for QC threshold

A "0.6 ± 0.005" target does not match this dataset. The empirical 5/95 band per-well is **0.612–0.700** (overall) and **0.638–0.707** for the CLiP-background controls. Per-strain bands are tighter than pooled bands by ~30% because they remove the inter-strain offset.
