# Scientific Qualification and Application Regression

Date: 2026-12-17

## Governing principle

The purpose of the SciPy-to-native-PyTorch migration is
to enable CPU and CUDA numerical execution without
compromising scientific accuracy.

FP64 remains mandatory.

## Mathematical qualification

For mathematical problems with known solutions, SciPy,
native PyTorch CPU, and native PyTorch CUDA must be
independently compared against the mathematical oracle.

SciPy is not the mathematical oracle.

The original frozen mathematical benchmark suites,
acceptance criteria, qualification evidence, and
reproducibility procedures remain unchanged.

## Application regression

Application regression testing establishes whether
Xopt and BAX continue to satisfy their functional and
scientific requirements after numerical migration.

For application workloads without analytically known
solutions, SciPy provides an established numerical
reference, not proof of the global optimum.

## Captured Gaussian process observation

The captured replay contains 11 observations.

The following values were recorded in the existing
scientific qualification evidence.

| Device | GP model | SciPy NLL | Native NLL |
|---|---|---:|---:|
| CPU | Horizontal | 0.907775029236 | 0.954480635785 |
| CUDA | Horizontal | 0.907774924531 | 0.954462891295 |
| CPU | Vertical | -0.635028693037 | -0.635029078512 |
| CUDA | Vertical | -0.635029109672 | -0.635029086540 |

The horizontal CPU objective difference is
approximately 0.046705607.

The existing replay acceptance criterion verifies
that the final objective does not exceed the initial
objective beyond its specified tolerance.

It does not establish equivalence to the SciPy
reference objective.

The horizontal discrepancy was present before the
GP invalid-trial recovery correction.

The root cause and scientific impact of the discrepancy
have not been established.

## Engineering disposition

Further investigation of this application-specific
numerical observation is deferred.

The migration closeout may proceed with this
limitation explicitly documented.

This decision does not constitute a claim of
numerical equivalence for the captured horizontal GP.

No scientific tolerances are relaxed.
No numerical algorithms are changed.
No additional performance benchmarks are required.

SciPy remains the default numerical backend.
Native execution remains explicitly selected.

## Future investigation

Use the existing captured-observation replay data,
scripts, environment manifests, and runbooks.

When investigation resumes:

1. Reproduce the recorded SciPy and native results.
2. Verify identical objective definitions, gradients,
   initial hyperparameters, and parameter bounds.
3. Capture solver termination reasons and final
   projected gradient norms.
4. Compare final hyperparameters.
5. Cross-restart SciPy and native PyTorch from each
   other's final solutions.
6. Evaluate posterior predictions and uncertainties.
7. Determine whether acquisition decisions are affected.
8. Document the root cause and corrective action.

Preserve the original evidence without replacing it
with results from unrelated workloads.

## Existing qualification evidence

- Xopt regression: 1046 passed, 2 skipped, 18 xfailed.
- Combined notebook qualification: 51 of 51.
- Original uniform-timeout notebook suite: 50 of 51.
- Targeted batched GP notebook recovery: both passed.
- Integrated native CPU and CUDA execution qualified.
- FP64 execution evidence preserved.
- Authenticated HTTP qualification completed.
- Regression warning inventory preserved.

See the accompanying acceptance documentation,
replay artifacts, and reproducibility runbooks.

The batched notebook timeout disposition is recorded
in batched-notebook-closeout.md.
