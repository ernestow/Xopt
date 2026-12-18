# Native PyTorch BAX integration — qualification closeout
**2026-12-17 | Patch 2, Revision 2 plus HTTP resume**

## Decision

I recommend keeping the existing opt-in FP64 implementation, not changing the numerical library or scientific tolerances. The corrected integrated and loopback HTTP numerical paths passed their defined gates. The package is ready for the remaining local documentation/replay-data and notebook qualification gates, not for production deployment or an upstream PR. The first captured GP fit's SciPy/native NLL difference is explicitly retained as a scientific limitation.

## Revisions and evidence

| Repository | Branch | Qualified starting HEAD |
|---|---|---|
| Xopt | feature/native-numerics | f60d025d5ae105f03611b444d66ffdf3e97530f3 |
| BAX algorithms | feature/native-numerics | 1f1e87d191897271c9f24c9abfa46ffdcbbab0fb |
| Native numerics | feature/phase8-lbfgsb-compatible | 91a6f493daadf6ce07eddc80315868b55de86904 |

Xopt and BAX have qualified uncommitted integration changes. Native numerics remains clean. The exact fork URLs must be verified using `git remote -v` on the workstation; do not infer repository ownership from branch names. The read-only Xopt comparison baseline is a separate worktree. Keep the development numerics repository and the compatibility worktree in the same project; do not create a new repository.

| Archive | SHA-256 | Evidence reviewed |
|---|---|---|
| phase8-patch2-r2-evidence-20261216-233406-kDcb4j.tgz | e94274302ede3a569eb9d5dd96b24811742bf190a17452da17e268f13261255b | 52 manifest files |
| phase8-patch2-r2-http-resume-evidence-20261217-001134-MueGQs.tgz | 84cd1a8efe87c830c20b95f7a22be420b6e477f8b78862bc8d13854b86aaec8a | 44 manifest files |
| phase8-source-review-20261217-004826-DfjacW.tgz | a728b929144cf3b8070e6313bb7a9b023983513a95fe373519fe4c04a6f696bc | 41 manifest files |
| phase8-patch2-r2-http-resume.tgz (uploaded copy) | 257f6e72b2e1225a9ec2fa36e376ea3dd9df964fda6e95bbdc6c5d6812782f03 | 7 manifest files; recovery specification |

The preceding original Patch 2 archive (SHA-256 d6c590bff7810857a6d1da91abac20f436b4b2c68b16dca3c036d212b86c645c) is retained by the qualification chain. Its 2,330 entries and workload acceptance were reported in RECOVERY.md and prior-manifest records, not re-read as raw original evidence in this review. Do not replace any archive with a closeout document.

The qualified environment is Python 3.12.15, PyTorch 2.14.1+cu130, NumPy 2.5.3, SciPy 1.18.1, BoTorch 0.18.1, GPyTorch 1.15.2; GPU NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU. See the evidence environment.log and pip-freeze.txt. All native numerical work must stay FP64, with no FP32/TF32 substitution, mixed precision or silent SciPy fallback.

## Qualification ledger

| Gate | Result | Locator |
|---|---|---|
| Original BAX dispatch, BAX regression, teaching notebook, four solenoid and eight emittance modes, fixed-reference replay | Retained pass; 9,000/9,000 fixed decisions agreed | RECOVERY.md; original archive manifest chain |
| GP recovery | 16 passed | R2 recovery.xml |
| Targeted Xopt | 173 passed | R2 phase7-targeted.xml |
| Fresh baseline/SciPy/native captured data | Pass under stated replay gate | R2 captured-{baseline,scipy,native}.json |
| Integrated CPU/CUDA | Both pass; ten steps, 20 observations each | R2 integrated/*/result.json |
| First HTTP attempt | Failed ten-step configuration assertion before first adaptive step | R2 authenticated-http.log |
| Corrected authenticated CPU/CUDA HTTP | Both pass; ten steps, 20 observations each | HTTP resume http/*/result.json |
| Full Xopt regression | 1,046 passed; 2 skipped; 18 xfailed; 0 unexpected failures; 564 warnings; 243.67 s | HTTP resume xopt-regression.xml/log |
| CPU-only client | 2 passed in separate run | HTTP resume cpu-client.xml |
| Native GP notebook | Executed, no error cells | HTTP resume executed notebook |
| Package/source integrity | Pass in both runs | Both gates.tsv, verify-source.log, final-integrity.log |
| Complete Xopt notebook suite | Pending local run (CI-equivalent smoke mode) | BAX companion docs/native-numerics/patch2/RUNBOOK.md |
| Final documentation application and exact replay CSV inventory | Pending workstation application | Closeout installer |
| Local commits, private numerical CI, personal Xopt fork CI | Not yet performed | BAX companion docs/native-numerics/patch2/RUNBOOK.md |
| Upstream PR/CI, cross-host/Kubernetes, production use | Not authorized / not qualified | Separate approval and deployment plan |

The original HTTP failure was configuration, not a demonstrated solver failure: the demo used n_iter=1. The qualification copy set n_obs_init and n_iter to 10; the original demo and all numerical source and limits stayed unchanged.

### Native execution record

| Route | GP solver | Acquisition | DE | Reconstruction | GP result SUCCESS |
|---|---:|---:|---:|---:|---:|
| Integrated CPU | 40 | 10 | 16 | 746 | 40/40 |
| Integrated CUDA | 30 | 10 | 12 | 644 | 30/30 |
| HTTP CPU | 20 | 10 | 10 | 240 | 20/20 |
| HTTP CUDA | 20 | 10 | 10 | 240 | 20/20 |

All 1,578 integrated and 600 HTTP event/result records reported the expected device and torch.float64. These counters verify instrumented numerical boundaries, not every internal kernel, speedup, scientific accuracy or independent test count. CUDA and CPU may follow different RNG streams and adaptive trajectories.

## GP recovery and scientific accuracy

An invalid covariance during GP line search caused a typed NanError on the earlier CUDA BAX workload. The exact raw hyperparameter vector was not captured; a fresh replay on the same observations did not trigger the error. The correction turns only NanError and NotPSDError after a finite starting objective/gradient into an FP64 positive-infinity rejected trial with zero derivative; the native line search then backtracks. Initial/unrelated exceptions propagate, exhausted attempts restore state and clear gradients, and the constructor raises when BoTorch retries are exhausted. Batched uncertainty about the failing row rejects the entire trial, rather than inventing scores.

The manufactured quadratic f(p)=(p−0.6)^2 has optimum p=0.6, objective 0. Starting at zero, trial p>0.75 deliberately raises the typed error. The test verifies recovery to absolute parameter error ≤1e−6 and objective ≤1e−12 on CPU/CUDA. Additional tests cover invalid start, unrelated errors, exhaustion, exact state restoration, and batched recovery. The source implements batched backward exception handling; the captured direct fault-injection test covers batched forward rather than a separate backward-specific injected case.

### Actual captured-observation replay (lower NLL is better for the same model/data)

| Model | Initial NLL | SciPy CPU | Native CPU | SciPy CUDA | Native CUDA |
|---|---:|---:|---:|---:|---:|
| 1 | 7.3653370173 | 0.9077750292 | 0.9544806358 | 0.9077749245 | 0.9544628913 |
| 2 | 7.1914580141 | −0.6350286930 | −0.6350290785 | −0.6350291097 | −0.6350290865 |

Model 1 native minus SciPy is +0.0467056065 on CPU and +0.0466879668 on CUDA; native CPU/CUDA differ by ~0.0000177445. The configured replay tests require a trained model, finite FP64 predictions/parameters and final NLL no greater than initial NLL +1e−6. They pass. They do **not** require native NLL within 1e−6 of SciPy for this replay. The separate shared-parameter joint-fit fixture does require one-sided native-versus-SciPy NLL agreement at 1e−6; it passed despite a recoverable CPU line-search warning. The two criteria must not be conflated. Model 1 is not demonstrated equivalent to SciPy. Do not adjust thresholds retrospectively. The reviewer must acknowledge this limitation before final scientific acceptance; a broader equivalence claim requires separately defined prediction-quality criteria.

BAX dispatch tests compare emittance, BMAG and objective at rtol=1e−3 and atol=1e−10 for deterministic scans, validate fixed-feature layout and repeatability, prevent fallback and reject FP32 and entirely nonfinite DE scores. These are existing fixture criteria, not blanket agreement for every beam setting. An iteration-limit result is not convergence.

## Warning dispositions

The BAX companion docs/native-numerics/patch2/WARNING_INVENTORY.tsv reconciles all 564 warnings from the final Xopt regression: 84 displayed groups and 46 unique normalized first-line signatures. For each group the inventory records source path, category, first line, occurrence count, pytest context and prior-log match. Comparison uses baseline-20261212-001523/baseline.log and final-20261213-171600/regression.log from the source archive; line numbers are excluded, source paths normalized and variable session UUIDs replaced. All signatures match at least one prior log; counts by workload can differ. Matching a signature does not independently prove absence of a regression or equality of all continuation lines.

| Warning | Disposition |
|---|---|
| Native GP LINE_SEARCH_FAILED | Already reported at Phase 7; test_shared_parameter_joint_fit[cpu] passes final training, NLL and FP64/device checks. Separate contract and fault-injection tests verify retry/rollback. Preserve warning and monitor; not universal convergence. |
| Cholesky diagonal jitter, 1e−8 | Baseline category; no change to jitter or kernel. Scientific gates passed. |
| Unknown SciPy option factr | Baseline category. Do not silently change frozen reference settings. |
| HTTP lost session finalize 404 | Prior test context, normalized transient session UUID. Not a failed authenticated qualification. |
| Dependency deprecations, scaling/standardization, optimization and other diagnostic warnings | Prior signature matches; retain inventory and address separately when maintenance is warranted. |
| Jupyter unencrypted TCP kernel transport | Outside pytest count. Loopback qualification is intended for trusted local execution; do not expose kernels or cloudpickle endpoints to untrusted users. Verify actual kernel binding/isolation on the workstation before local notebook qualification. |

No warning filtering/suppression, solver parameter changes, new dependencies or performance benchmarking are proposed.

## Review sign-off checklist

- [x] Archive hashes and internal manifests verified for supplied inputs.
- [x] Recorded integrated and HTTP events verified; original HTTP assertion identified.
- [x] GP recovery and BAX dispatch source/tests reviewed; warning signatures reconciled.
- [x] Documentation candidate, Word guide, teaching notebook markdown and runbook updated.
- [ ] Restore the exact original 11-row CSV from the correction package (not a later HTTP dataset); ensure intended tracking.
- [ ] Apply review package on Fedora; verify source integrity and documentation diff.
- [ ] Run comprehensive CI-equivalent local notebook suite, including existing isolated HTTP helpers; inspect failures and executed outputs.
- [ ] Review and explicitly acknowledge captured model 1 NLL limitation; verify local notebook isolation.
- [ ] Obtain final local acceptance, stage and review only intended changes; commit locally.
- [ ] Private numerical repository CI (actual numerical tests, not infrastructure-only CI), then personal Xopt fork CI using gh. Verify all required checks for exact revisions.
- [ ] Obtain explicit upstream PR/CI approval from Ernest. Deployment qualification remains separate.
