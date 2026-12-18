# Native FP64 numerical optimization

See [independent acceptance scope and tolerance rationale](FINAL_ACCEPTANCE_SCOPE.md)
for the final qualification boundaries and known test-suite risk.

Xopt optionally uses the separately installed `torch_numerics` library for
Gaussian process fitting and continuous acquisition optimization. SciPy and
Adam remain the defaults. Native execution never silently falls back to SciPy.

## Installation

Use Python 3.12 and the qualified PyTorch/BoTorch/GPyTorch environment
(2.14.1 / 0.18.1 / 1.15.2). Obtain authorized access to the numerical library,
check out the frozen revision `0de8311a44347d660c359ad95742f82c96551a52`
in a detached worktree, and install it with `python -m pip install --no-deps
--no-build-isolation -e /path/to/frozen-worktree` (one command). Install Xopt
editable in the same environment. Verify both resolved import paths and clean
Git revisions; editable package version strings alone do not establish provenance.
The public examples skip when the optional library is absent; set
`REQUIRE_NATIVE_NUMERICS=1` for mandatory integration qualification.

## Configuration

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

Set `use_cuda: true` on the Bayesian generator to request CUDA. Verify actual
FP64 model and candidate placement. In Python, pass the same dictionaries to
the generator constructor. See the native numerics notebook for an example.

## Supported scope and behavior

Native fitting accepts StandardModelConstructor and BatchedModelConstructor.
Approximate and time-dependent constructors remain unsupported. The expanded
constructor scope requires the follow-up CPU/CUDA qualification described in
FINAL_ACCEPTANCE_SCOPE.md. The hook routes independent and shared parameters
to batched and joint solvers respectively.
Native acquisition supports finite continuous boxes and q=1 only. Discrete
variables, explicit solver constraints, timeouts and additional training kwargs
are unsupported. Fixed features and outcome constraints are handled by Xopt's
acquisition wrappers; this does not guarantee physical constraint satisfaction.

BoTorch owns retries and prior resampling. SUCCESS and STOPPED retain finite,
feasible fitting iterates; FAILURE restores parameters and emits an
OptimizationWarning. A failed independent batch member rejects the whole
attempt. Native acquisition selects only successful finite feasible restarts;
this deliberately differs from SciPy's best-candidate policy. Solver status is
not an accuracy certificate. Native maxls=100 (SciPy default 20), history_size=10
(SciPy maxcor=10); gtol and ftol have corresponding definitions.

## Compatibility and qualification

The train_config serialization repair preserves subclass fields for Adam and
L-BFGS configurations. Older clients or servers may reject these payloads.
Use matching integration revisions; mixed-version interoperability is not
qualified. The repair is intended for separate upstream review.

Run `bash scripts/validate_native_numerics.sh` from a clean committed checkout
with the frozen library installed and CUDA available. It records provenance,
executes targeted and regression tests, CPU-only client tests, all notebooks
and lint. Internal qualification history is maintained separately by the
numerical project. No performance superiority or production readiness is claimed.

For CPU-only qualification, use `bash scripts/validate_native_numerics.sh --cpu-only`.
CUDA-specific cases are skipped in that mode; it is not a substitute for CUDA qualification.
The independent-batch routing checks parameter shapes and declared owner batch shapes;
custom modules without batch metadata require particular care. Scientific acceptance
uses fixed starts, one-sided objective comparisons against SciPy, and explicit CPU/CUDA
agreement checks. These are fixture-specific correctness checks, not general error bounds.

### Shared parameters and result validation

A parameter's leading dimension is not sufficient to establish independent GP
outputs. Native fitting requires a matching declared owner batch shape (or the
standard homoskedastic noise module with matching parameter dimensions); unknown
owners use joint optimization. Shared linear-mean weights are a regression case.
Batched objective values must be FP64 tensors on the solver device with one value
per row. Invalid results trigger whole-batch rollback. The shared-parameter
reference test compares joint SciPy and native fits from the same initial state,
records retry counts, and checks one-sided NLL agreement at 1e-6. Retry trajectories
may differ; successful termination alone is not a scientific accuracy certificate.

### Phase 8 GP trial recovery

See [escaped defect and reproduction](phase8-gp-recovery/README.md). Typed
linear-operator numerical exceptions after a finite starting evaluation are
rejected by native backtracking. Initial and unrelated exceptions propagate;
exhausted native fitting retries raise instead of returning an untrained model.
This targeted correction is not a new blanket guarantee for custom kernels.

**Qualification update (2026-12-17):** See [GP recovery status](phase8-gp-recovery/README.md) and [acceptance evidence](phase8-gp-recovery/ACCEPTANCE.md). CPU/CUDA integrated and authenticated loopback qualification passed; comprehensive notebook qualification and CI are pending.

- [Scientific qualification and application regression disposition](phase8-gp-recovery/SCIENTIFIC_DISPOSITION.md)
