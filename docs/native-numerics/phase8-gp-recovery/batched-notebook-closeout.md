# Batched GP Notebook Qualification

Date: 2026-12-17

## Qualification results

| Implementation | Result | Total duration |
|---|---|---:|
| Baseline Xopt | PASS | 890 s |
| Migrated Xopt | PASS | 917 s |

Both runs retained all 50 iterations and used a
diagnostic per-cell timeout of 1800 seconds.

Baseline revision: `3f3dc0954fc9a9906f2ea9cf196eefd9d7817072`

Migrated base revision: `f60d025d5ae105f03611b444d66ffdf3e97530f3`
with the qualified working-tree modifications.

Python: 3.12.15

PyTorch: 2.14.1+cu130

CUDA available: True

## Executed notebook evidence

### Baseline

Executed notebook SHA256: `3d01e16975dbbc6da407a146392676aaf6d3820dec355712e18f453e95ee260d`

| Cell | Execution duration (s) |
|---:|---:|
| 1 | 1.349 |
| 2 | 0.005 |
| 3 | 0.015 |
| 5 | 886.943 |
| 7 | 0.106 |
| 8 | 0.061 |

### Migrated

Executed notebook SHA256: `36a14a6c2a7d41e3085916321221c994f4ed82bb67d750ddd8b68fd1420e1de7`

| Cell | Execution duration (s) |
|---:|---:|
| 1 | 1.391 |
| 2 | 0.005 |
| 3 | 0.021 |
| 5 | 912.934 |
| 7 | 0.082 |
| 8 | 0.066 |

## Engineering disposition

The original 600-second notebook qualification timed out.
Both baseline and migrated implementations subsequently
completed the unchanged notebook with a 1800-second
diagnostic per-cell timeout.

The combined notebook qualification is 51/51.
The original uniform 600-second suite remains 50/51.

No numerical algorithms, scientific tolerances, iteration
counts, or CI timeout settings were changed.

These single-run durations are diagnostic observations,
not statistically qualified performance measurements.

Notebook completion establishes compatibility for its
configured backend. Native CPU/CUDA execution is qualified
separately by the integrated numerical execution evidence.

The existing CI timeout remains a configuration risk
to be evaluated during authorized fork CI.
