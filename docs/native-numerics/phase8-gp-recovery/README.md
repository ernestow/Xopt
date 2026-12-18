# Escaped Phase 7 defect — invalid GP line-search evaluation

Phase 8 integration evidence (SHA-256
`d6c590bff7810857a6d1da91abac20f436b4b2c68b16dca3c036d212b86c645c`)
contains a CUDA BAX adaptive run stopped by a `linear_operator.utils.errors.NanError`
in the scalar native GP closure. The second adaptive step had 11 finite
observations; the reported matrix had 110/121 NaN entries. The
`cholesky_cpu` string is not proof of execution on CPU. The original 11 observations are preserved in the Patch 2-R2 correction package. Restore the exact observations.csv (SHA-256 1b5db0ac46e51945c061a3d50feeaff82bca28816807bf857580c7a6a11a1c02) before replay. The source archive omitted this CSV; never use a later successful run as a substitute. The exact offending hyperparameter
vector was not captured by the original notebook; do not infer a specific
kernel parameter or claim the fresh replay is the identical trajectory.

The legacy numerical solver already rejects nonfinite objective values.
This adapter catches only NanError and NotPSDError during trial evaluation
after a finite loss and finite gradient have been seen. It returns a
device-local FP64 +infinity objective with a zero derivative. Existing Armijo
logic rejects the trial and shrinks its step; the solver's last accepted
iterate remains authoritative. Independent batched evaluation rejects the
whole attempted vector evaluation when the exception does not identify a
row; it does not fabricate a finite score for another row. This can cost
additional backtracking but does not change the objective. An initial
exception, unrelated program error, invalid precision/device, or exhausted
line search is not declared successful. Failure restores model state;
the standard native constructor now propagates exhausted BoTorch retries
instead of returning an untrained model. SciPy and Adam behavior unchanged.
The first rejected evaluation logs its exception and device; the result
message records the count. Debug logs include raw parameter ranges.
No jitter, kernel, bounds, solver tolerance or frozen library changes.

The fault-injection tests use the actual native line search, a known
quadratic minimum, typed errors and CPU/CUDA FP64. They also exercise
initial errors, unrelated errors, exhaustion, rollback and batched
recovery. The fixed BAX observation replay records both SciPy and native
NLL and raw parameter vectors when a closure raises. The baseline and
SciPy runs are diagnostic; fresh fits may not reproduce the adaptive
RNG/model state. The patched fits must both produce finite predictions,
remain in FP64, finish trained and not increase the initial NLL (allow
the existing 1e-6 absolute objective tolerance). The original full
integrated adaptive notebook is rerun on CPU and CUDA without reducing
the number of steps. No exact trajectory or new cross-solver tolerance
is implied. Previously passed scientific fixture tolerances are unchanged.

Status (2026-12-17): Fedora CPU/CUDA recovery, targeted Xopt, integrated adaptive, authenticated loopback and full regression gates passed. The fresh observation replay did not reproduce the original exception. The first native fit has a higher final NLL than SciPy; it passes the replay improvement criterion, not a cross-solver equivalence criterion. See [acceptance evidence](ACCEPTANCE.md). The complete local Xopt notebook suite, dataset restoration, final review, private and personal-fork CI, and explicit upstream approval remain required. Preserve Phase 7 and Phase 8 evidence.

See the [illustrated explanation](TEACHING.md) for the manufactured trial-recovery regression.
