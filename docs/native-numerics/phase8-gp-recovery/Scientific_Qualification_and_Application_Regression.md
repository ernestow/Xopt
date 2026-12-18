# Scientific qualification and application regression

Engineering closeout companion • 2026-12-17

## 01. Scientific qualification and application regression

SciPy → native PyTorch CPU / CUDA  |  Xopt and BAX  |  Engineering closeout record  |  17 December 2026

> **The goal was never simply to replace SciPy with something that runs on a GPU. The goal is to replace SciPy with a scientifically qualified native PyTorch implementation that can run on either CPU or CUDA without compromising numerical accuracy.**

I distinguish mathematical correctness from application regression. For a problem with a known solution, mathematics is the oracle. SciPy, native PyTorch CPU and native PyTorch CUDA are independently evaluated against that oracle. SciPy is not the mathematical truth.

*Figure 1. Two complementary qualification paths. Neither substitutes for the other. (Illustrated in the companion Word document.)*

| Question | Mathematical qualification | Application regression |
| --- | --- | --- |
| What is being tested? | Numerical engine and objective | Complete application behavior after migration |
| Reference | Independent exact solution | Requirements; SciPy reference when truth is unknown |
| What counts as success? | Each solver meets the frozen error tolerances | Functional and scientific requirements are met |
| Example | Known covariance scale a = 2 | Xopt fits a GP; BAX reconstructs emittance; HTTP session completes |

Decision: retain the completed known-solution studies and their evidence. Document the captured GP discrepancy as an unresolved application-specific observation, preserve the replay, and continue closeout without a new benchmark campaign.

## 02. The original frozen L-BFGS-B problems

The November 30, 2026 Version 3 development plan defined three standalone mathematical problems. These are not accelerator-data benchmarks. The following formulas and plots are analytical illustrations, not new measured results.

*Figure 2. Exact constrained minimum, synthetic reconstruction data, and covariance likelihood relative to its minimum. (Illustrated in the companion Word document.)*

### 1. Bounded quadratic — active bounds

**f(x,y) = (x − 3)² + 2(y − 2)²;   0 ≤ x ≤ 2,  0 ≤ y ≤ 4**

Start (0.5, 3). The exact solution is (2, 2), with f* = 1. The raw gradient is (−2, 0), but the projected gradient is zero at the active bound.

### 2. Positive matrix fitting — reconstruction mathematics

**g(t) = u²t² + 2uvρt + v²;   y(t) = 4t² + 3t + 9**

Use 21 equally spaced samples from −3 to 3; bounds u,v ∈ [0.1, 5], ρ ∈ [−0.99, 0.99]; start (1, 2, 0). The unique positive-scale solution is (2, 3, 0.25). Absolute-residual and squared-residual objectives both have minimum zero. The absolute-residual loss is nonsmooth at zero; use parameter and residual accuracy rather than demanding a zero autodiff gradient.

### 3. Gaussian covariance-scale likelihood — GP mathematics

**K(a) = aK₀;   L(a) = ½ yᵀK(a)⁻¹y + ½ log det K(a)**

With K₀,ij = 0.5^|i−j|, n = 4, and y = chol(K₀)z for z = (√2, √2, √2, √2), the quadratic form is 8. Bounds [0.3, 4], start 1. Thus L(a) = 4/a + 2 log(a) + C and L′(a) = −4/a² + 2/a. The exact optimum is a* = 2. Evaluate the full matrix objective; use the scalar expression as the independent oracle.

Source: LBFGSB_Benchmark_Development_Plan_v3.docx (30 Nov 2026), sections 1–6. The separate DE known-solution suite remains frozen; this note does not redefine or rerun it.

## 03. Does the application still work?

A regression is an unintended loss of previously working behavior or quality after a software change. Regression tests check that existing requirements remain satisfied. A different numerical result is not automatically a regression: its significance depends on the scientific acceptance criteria. This use of “regression” is software testing, not statistical regression.

> **Car analogy: a laboratory engine test establishes that the replacement engine works. Installing it in a car and checking the transmission, cooling, electronics and driving behavior establishes that it works in the complete vehicle.**

### Examples in Xopt and BAX

| Area | What application regression checks |
| --- | --- |
| GP model fitting | Model training completes, predictions and uncertainties are finite, fitting failures propagate correctly, invalid line-search trials recover as intended. |
| Acquisition optimization | Valid candidates, bounds, expected shapes and objective/gradient contracts are preserved. |
| BAX reconstruction | Beam covariance, emittance and BMAG remain scientifically acceptable; physical constraints and invalid-data handling are preserved. |
| HTTPGenerator | Configuration serialization, authenticated communication and remote session execution remain functional. |
| Device and precision | Native CPU/CUDA selection works; FP64 is preserved and there is no silent SciPy fallback for the selected native path. |
| Notebooks and defaults | Existing examples run; default SciPy behavior is retained; native execution is explicitly selected. |

### Acceptance hierarchy

For synthetic application data with a known solution, compare against mathematical truth as well as checking integration. For real accelerator observations without a known exact optimum, compare against a qualified reference and application requirements. Different local minima or termination paths may occur; neither SciPy agreement nor an improved objective alone proves global optimality.

The Version 3 plan proposed FP64, bound violation ≤ 10⁻¹², quadratic parameter/objective error and projected gradient ≤ 10⁻⁶, matrix parameter error ≤ 10⁻⁵ and residual ≤ 10⁻³, likelihood scale error and projected gradient ≤ 10⁻⁶. These are plan targets, not newly verified final thresholds. The implemented frozen tests and reports remain the source of truth; no tolerances are changed here.

## 04. Captured horizontal GP observation

The 11-observation replay was introduced to investigate recoverable invalid GP line-search evaluations. It is an application-specific numerical comparison, not a mathematical oracle. The exact global optimum is unknown.

| Device / model | Initial NLL | SciPy final NLL | Native final NLL |
| --- | --- | --- | --- |
| CPU / horizontal | 7.365337017 | 0.907775029236 | 0.954480635785 |
| CUDA / horizontal | 7.365337017 | 0.907774924531 | 0.954462891295 |
| CPU / vertical | 7.191458014 | −0.635028693037 | −0.635029078512 |
| CUDA / vertical | 7.191458014 | −0.635029109672 | −0.635029086540 |

*Figure 3. Recorded horizontal-model NLL values. Native final NLL is higher by about 0.046706 (CPU) and 0.046688 (CUDA). Vertical differences are much smaller (about 3.86 × 10⁻⁷ and 2.31 × 10⁻⁸). (Illustrated in the companion Word document.)*

### Why the existing replay passed

**NLLfinal ≤ NLLinitial + 10⁻⁶**

The replay checks improvement over the initial objective, not equivalence to SciPy. Both horizontal results improve substantially. SciPy nevertheless obtained a lower objective in this replay. The gap cannot be dismissed as FP64 rounding error. It existed before the invalid-trial recovery correction; the captured native replay recorded no closure faults.

Different line-search methods are a plausible explanation, not a confirmed root cause. The replay did not establish whether termination, active bounds, a different local minimum, or another issue explains the gap. The effect on posterior predictions, acquisition decisions and beam physics is not established.

> **Disposition: defer investigation; do not claim horizontal GP equivalence or a resolved root cause. This does not invalidate the known-solution studies. It also does not establish unrestricted production readiness for the native path. Keep SciPy as the default and native execution opt-in.**

## 05. Preserve the evidence and the path back

Retain the original captured observations, replay script, frozen hashes, initial conditions, bounds, objective definitions, environment manifests, executed notebooks and original logs. Keep raw data in an approved location; do not substitute the integrated-workload observations for the original 11-observation dataset.

### Repository identity at the recorded pre-commit review

| Repository / personal origin | Branch | Base revision |
| --- | --- | --- |
| ernestow/DE_SciPy_PyTorch_CPU_CUDA | feature/phase8-lbfgsb-compatible | 91a6f493daad |
| ernestow/bax_algorithms | feature/native-numerics | 1f1e87d19189 |
| ernestow/Xopt | feature/native-numerics | f60d025d5ae1 |

The native library was clean. BAX and Xopt had staged changes on top of the listed bases. Record the final commit hashes after committing. Baseline Xopt: 3f3dc0954fc9a9906f2ea9cf196eefd9d7817072. Recorded environment: xopt-numerics-dev, Python 3.12.15, PyTorch 2.14.1+cu130, RTX PRO 2000 Blackwell laptop GPU; use the original manifests for complete dependencies.

### Existing repository runbooks (relative to each repository root)

Xopt: docs/native-numerics/phase8-gp-recovery/ — RUNBOOK.md, ACCEPTANCE.md, SCIENTIFIC_DISPOSITION.md, replay_gp.py, run_notebooks.py, batched-notebook-closeout.md. BAX: docs/native-numerics/patch2/ — RUNBOOK.md, ACCEPTANCE.md, REVIEW.md, RECOVERY.md, qualify_integrated.py, qualify_http.py, native_dispatch.ipynb and WARNING_INVENTORY.tsv.

### Deferred investigation procedure — only when resumed

1. Verify the original data and evidence hashes and restore the recorded environment and revisions. 2. Follow the existing replay runbook to reproduce the SciPy and native CPU/CUDA results. 3. Confirm identical initial hyperparameters, objective, gradients and bounds. 4. Capture termination reasons, projected gradient norms and final hyperparameters. 5. Cross-restart each solver from the other’s final solution. 6. Compare posterior predictions, uncertainties and acquisition decisions. 7. Document root cause, scientific impact and corrective action; add a targeted regression test if warranted.

> **Evidence preservation check: observations.csv is not listed in the supplied staged Xopt inventory. That does not prove it is absent locally; it may be ignored or stored separately. Confirm its location and checksum against the original replay package, and retain an approved retrievable copy. Do not force-add raw accelerator data to a public fork.**

## 06. Finish the migration without reopening the studies

| Recorded qualification | Disposition |
| --- | --- |
| Xopt regression | 1,046 passed; 2 skipped; 18 xfailed |
| Notebook qualification | 51/51 combined; original uniform 600 s suite 50/51 |
| Batched GP notebook | Baseline cell 5: 886.943 s; migrated: 912.934 s. Both pass with 1,800 s per-cell diagnostic timeout. |
| Integrated native CPU/CUDA and authenticated HTTP | Recorded qualification passed; HTTP evidence is loopback, not Kubernetes or cross-host. |
| Warnings and lint | 564 regression warnings classified; Xopt/BAX lint passed in recorded qualification. |
| Latest pre-commit validation | BAX: 17 staged files; Xopt: 14 staged files. Both PASS; native library clean. No commits or pushes. |

The existing 600 s CI notebook timeout remains a configuration risk; no CI setting was changed. The two notebook timings are diagnostic observations, not performance benchmarks. The generated TSV CRLF issue was corrected before the latest log; the latest normalization found zero CRLF sequences and staged whitespace validation passed.

### Release sequence

Complete documentation and local evidence-preservation checks → review staged changes and commit locally → qualify the private native numerical repository using gh → qualify the personal BAX repository and Xopt fork → final review and explicit authorization → only then official upstream PR/CI. No new performance benchmarks, no new mathematical benchmark families, no relaxed tolerances, and no upstream activity without authorization.

### Evidence to retain (recorded filenames under $HOME/Downloads)

phase8-patch2-r2.tgz (original replay package); phase8-patch2-r2-evidence-20261216-233406-kDcb4j.tgz; phase8-patch2-r2-http-resume-evidence-20261217-001134-MueGQs.tgz; phase8-closeout-notebooks-3cbjhm_0.tar.gz; phase8-batched-gp-closeout-muU7Qa/ (targeted executed notebooks and logs). Preserve original manifests and SHA256 values; confirm availability locally.

### Record basis and scope

Based on the 17 December 2026 qualification discussion, original L-BFGS-B plan v3, recorded replay and notebook results, and terminal transcript Pasted text(20261218-045831).txt, lines 245–337. This explanatory companion supplements SCIENTIFIC_DISPOSITION.md; it does not replace acceptance reports, alter code or rerun tests. The raw evidence archives and live repositories were not revalidated while authoring this note.
