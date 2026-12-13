# Phase 7 — Native numerical integration

Initial local functional qualification completed on December 13, 2026.
Review remediation is in progress; historical results below do not qualify the revised code. Requires the separately installed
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
boxes are supported. Fixed features require qualification; discrete search, explicit solver constraints and timeouts are rejected.
Unsuccessful native acquisition restarts are excluded from candidate
selection and reported in diagnostics. Xopt selects the highest-scoring
successful, finite, box-feasible FP64 candidate on the requested device.
If no valid restart remains, Xopt raises an explicit error. No SciPy
fallback is performed.

Native GP fitting uses the BoTorch optimizer hook, preserving its retry and
warning orchestration. Independent batched fitting remains pending review remediation.
It uses BoTorch's negative marginal likelihood closure and raw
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

## Optional dependency and CI

Install the authorized numerical checkout at the frozen library revision
`0de8311a44347d660c359ad95742f82c96551a52` using
`python -m pip install --no-deps --no-build-isolation -e <numerical-checkout> --config-settings editable_mode=strict`.
Verify provenance separately; the package version alone is insufficient.
The public notebook skips when the optional dependency is absent. Private
qualification must set `REQUIRE_NATIVE_NUMERICS=1` so absence is an error.
Independent GP batches use per-row native optimization; shared parameters
retain joint fitting. Qualification of these paths is pending.

### Fitting and configuration compatibility

Finite feasible SUCCESS and STOPPED results retain the final iterate. FAILURE
(including invalid numerical results) restores parameters and emits
OptimizationWarning. Independent batches aggregate failures conservatively:
any failed member rejects the entire attempt. BoTorch owns retry orchestration.
The train_config serialization repair preserves subclass fields for Adam and
both L-BFGS-B methods. Older servers with the base-only schema may reject these
payloads; use matching integration revisions on client and server. No released
minimum compatible version has been established. Extract the serialization fix
into a separate upstream change before submission.

### Final qualification and CI

The scientific acceptance suite compares independent batched GP losses with
separate native fits and a SciPy reference from the same starting state. The
absolute NLL tolerances (0.0002 native, 0.002 SciPy) are proposed correctness
criteria, not performance claims. Shared trainable parameters require joint
optimization. The constrained fixed-feature generator test verifies candidate
bounds and actual FP64 model/candidate placement; it does not guarantee that a
physical outcome constraint will be satisfied at an unevaluated candidate.

Run `bash scripts/validate_native_numerics.sh` from a clean committed integration
checkout with the pinned editable numerical library and CUDA environment active.
The evidence directory records the source revision, CPU/CUDA provenance, package
versions, regression results, notebook status and lint. A private numerical
repository workflow must run native CPU acceptance with the exact public Xopt
commit. The public fork must not receive private numerical source or credentials.
GPU acceptance is performed locally. Mixed-version HTTP interoperability is not
qualified; use matching client and server revisions. The train-config
serialization correction affects existing Adam and L-BFGS configurations and
should be reviewed separately before upstream submission.
