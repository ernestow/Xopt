# Phase 7 independent acceptance — qualification boundaries

The independent review accepted Xopt `91d29fdf` with minor findings. The
frozen library remains `0de8311a`. This addendum narrows the claims, not the
runtime API. The new fault-injection tests require local execution before
claiming their results.

## N1 and N3 — expanded constructor qualification

The follow-up patch enables BatchedModelConstructor and adds CPU/CUDA reference
checks for independent and shared parameters, fixed noise, heteroskedastic
models, custom covariance and mean modules, and cached hyperparameters. The
fixed-noise constructor delegates likelihood creation to SingleTaskGP so that
variance normalization and batch layout are consistent with the training targets.
The six earlier guard tests passed on CPU and CUDA. Expanded tests must pass
before these additional fixtures are considered qualified. Arbitrary custom
modules are not universally certified.

## N2 — APOSMM multiprocessing

The test fixture selects spawn for libEnsemble's local optimizer Process, Queue
and Event together, without changing the application's global start method.
The stale non-strict xfail is removed and the fork warning is treated as an
error. Retain the watchdog; the original hang's root cause remains unproven.
This change qualifies the test harness, not every external APOSMM deployment.

## N5 — tolerance rationale

The following are engineering acceptance thresholds for the fixed fixtures,
not universal error bounds or statistically calibrated margins. The original
review did not establish a derivation for each number. The rationale below
explains their intended use retrospectively.

- Native vs SciPy NLL and acquisition value: one-sided absolute 1e-6. Local
  solvers can reach different iterates; accept no material degradation of the
  objective, not identical trajectories. The GP fixture uses gtol=1e-7 and
  ftol=1e-12; neither stopping criterion guarantees an objective error bound.
- Independent batch vs separate native fits: absolute 1e-7, a tighter
  implementation-consistency check on the same mathematical problem.
- CPU vs CUDA NLL and acquisition value: absolute 1e-8, allowing differences
  in FP64 reduction order and linear algebra without requiring bit identity.
- CPU vs CUDA hyperparameters: absolute and relative 1e-5, since parameters
  can be less well identified than objective values in a flat loss landscape.

These thresholds are unchanged. Their suitability must be reassessed for new
fixtures, scaling or conditioning. Solver success alone is not accuracy.

## N4, N8 and N9 — executable acceptance

The CUDA HTTP test launches a separate authenticated loopback server and records
actual FP64 CUDA solver and acquisition inputs inside that interpreter. This is
not cross-host or production deployment qualification. The acquisition optimizer
rejects mismatched registered parameter/buffer devices and floating dtypes before
optimization. The dependency contract tests require BoTorch 0.18.1 and GPyTorch
1.15.2 and check batch shape, noise ownership and per-row loss; upgrades require
reviewing these contracts and rerunning the scientific suite before changing the
expected versions. No silent fallback or precision reduction is introduced.

All expanded qualification claims remain pending local execution of the final
validation script. Preserve the independently accepted 91d29fdf evidence.
