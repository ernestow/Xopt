# Phase 7 — Native numerical integration

Local functional qualification completed on December 13, 2026. Requires the separately installed
Phase 6 torch-numerics 0.1.0 package and its qualified Python/PyTorch environment.
The existing SciPy and Adam defaults are unchanged. No new mandatory dependency.

```yaml
numerical_optimizer:
  name: native_LBFGS
  max_time: null
gp_constructor:
  name: standard
  train_method: native_lbfgs
  train_config:
    maxiter: 500
    gtol: 1.0e-5
    ftol: 2.2e-9
```

Set `use_cuda: true` on the Bayesian generator for CUDA; verify the actual
model and candidate device. The native acquisition path uses BoTorch initial
conditions and the Phase 6 candidate generator; only q=1 finite continuous
boxes are supported. Fixed features already wrapped by Xopt are intended to
work; discrete search, explicit solver constraints and timeouts are rejected.
Unsuccessful native acquisition restarts are excluded from candidate
selection and reported in diagnostics. Xopt selects the highest-scoring
successful, finite, box-feasible FP64 candidate on the requested device.
If no valid restart remains, Xopt raises an explicit error. No SciPy
fallback is performed.

Native GP fitting uses BoTorch's negative marginal likelihood closure and raw
parameter bounds, flattens the joint trainable parameter vector (including
shared parameters), and supplies its exact first derivative to the native
solver. It restores model state on failure and does not retry using SciPy.
Timeouts and additional train_kwargs are unsupported. FP64 is mandatory.
Batched, fixed-feature, outcome-constrained and remote execution require
qualification; this patch does not claim production readiness.

## Reproduce

Use the isolated Xopt integration environment with the pinned numerical library.
Run `bash scripts/validate_native_numerics.sh` from the Xopt worktree. It runs targeted
CPU/CUDA and remote tests, the complete regression suite, all tracked notebooks
with smoke reductions disabled, and pre-commit. Evidence is outside the repo.
The HTTP notebook runner is copied into the evidence directory and modified
only there to disable smoke mode. No benchmarking, commits or pushes.
The original baseline smoke suite was 49/50, with the remaining full-workload
instrumented diagnostic passing in 979 seconds. Full baseline and coexistence
qualification were deferred into the integrated validation by user decision.


## Local qualification results

- Xopt baseline: 3f3dc0954fc9a9906f2ea9cf196eefd9d7817072.
- Numerical library: 0de8311a44347d660c359ad95742f82c96551a52.
- torch-numerics: 0.1.0.
- Python: 3.12.15.
- PyTorch: 2.14.1+cu130.
- Native integration tests: 19 passed.
- Full regression: 912 collected, 888 passed, 2 skipped,
  18 expected failures, 4 unexpected passes.
- Regression failures and errors: zero.
- Line coverage: 95.02%.
- Branch coverage: 86.19%.
- Native notebook: CPU and CUDA FP64 model and candidate checks passed.
- Final pre-commit: passed.

All 50 pre-existing notebooks passed in full-workload mode before
the final multistart acceptance correction. The new native notebook,
targeted tests, full regression and lint passed after that correction.

Evidence run identifiers:

- native-validation-20261212-200818
- native-final-20261213-061503

These results establish local functional qualification, not production
readiness or controlled performance superiority. Fork CI, BAX integration,
integrated scientific validation and remote deployment remain pending.

The Phase 6 numerical library was not modified during this integration.
