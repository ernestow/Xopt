# Why a GP optimizer must reject invalid trial points

An optimizer uses the loss and its derivative to choose a trial
hyperparameter vector. Even if the starting model is valid, a proposed
kernel length scale, covariance or noise state can produce an invalid
matrix. Cholesky factorization then cannot evaluate the negative marginal
log-likelihood. That is not evidence that the starting model was invalid.

![Illustrative line search with a rejected invalid trial and successful backtracking](trial-recovery.png)

The figure describes the manufactured regression fixture, not measured
BAX timings or GP objective values. The starting parameter is 0, the
quadratic minimum is 0.6, and evaluation is deliberately invalid above
0.75. A first step to 1.2 raises a typed numerical exception. A half step
to 0.6 is valid. The FP64 native solver already halves rejected trial
steps; translating only a recoverable covariance exception to an
infinite trial loss reconnects that existing behavior.

Initial invalid point: raise, do not invent a starting objective.
Trial covariance failure after a finite starting evaluation: reject and
backtrack. Exhausted line search: report failure and restore the model.
Unrelated exception: propagate. For a batched kernel that cannot identify
the failed row, reject the entire attempted vector evaluation rather than
invent values for other rows. Neither precision, model physics, nor
the stopping thresholds change.

See test_native_trial_recovery.py for the CPU/CUDA executable example
and replay_gp.py for the captured real BAX observation experiment.

## Qualification update (2026-12-17)

The manufactured tests passed on CPU and CUDA. The captured 11-observation replay improved NLL on both devices, but did not recreate the original invalid trial. The first model's native final NLL is approximately 0.0467 higher than SciPy; the second agrees closely. The replay was an improvement/finiteness test rather than a strict solver-equivalence test. See [acceptance evidence](ACCEPTANCE.md).
