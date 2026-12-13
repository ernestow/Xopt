# Phase 7 — Local qualification

Date: 2026-12-13

## Qualified revisions

- Xopt: 6a332ef4da1e17eccf9b8b9fb8df7a1f706a2aee
- Numerical library: 0de8311a44347d660c359ad95742f82c96551a52
- torch_numerics: 0.1.0
- PyTorch: 2.14.1+cu130
- CUDA runtime: 13.0
- Numerical precision: FP64 on CPU and CUDA

## Results

| Check | Result |
|---|---|
| Targeted acceptance | 69 passed |
| Regression collected | 962 |
| Regression passed | 938 |
| Regression failures | 0 |
| Skipped | 2 |
| Expected failures | 18 |
| Unexpected passes | 4 |
| Regression duration | 442.19 seconds |
| Reported line coverage | 95.05% |
| Reported branch coverage | 86.16% |
| Jupyter notebooks | 51/51 passed |
| Lint | Passed |
| Qualification return code | 0 |
| Frozen library provenance | Passed |

## Qualification exceptions

The regression assertions completed successfully, but pytest
encountered a process shutdown hang. The blocked child process
was terminated manually, allowing pytest and the qualification
script to continue. The root cause remains unresolved.

The coverage XML was generated before recovery. Additional
subprocess coverage files remain in the evidence archive.
Reported coverage is therefore not claimed to include every
subprocess contribution.

All 51 notebooks returned zero. Executed notebook artifacts
are retained for 48 notebooks. The three HTTP notebooks
retain execution logs rather than executed notebook artifacts.

A subsequent closeout commit corrects the qualification
script's Bash failure propagation. It does not modify
numerical implementation or test assertions.

## Deferred work

- Mixed-version HTTP compatibility.
- Separate upstream serialization fix preparation.
- Root-cause investigation of the pytest shutdown hang.

## Evidence

Archive: phase7-final-qualification-20261213-075220.tgz

SHA-256:

e4fa57c28fa8f663fa00d11736e5c8765ca5ebd919c36bde941e030aa9997f6a

All 207 manifest entries were verified.

Personal repository CI remains pending at the time of this
local qualification record.
