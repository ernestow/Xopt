# Xopt CI Qualification

Public compatibility CI retains the existing Python and
operating-system test matrix.

Native-dependent test modules and HTTP cases are executed
in private CI using the complete Xopt regression suite,
including the qualified BAX and native numerics revisions.

The native numerics notebook is executed in private CI.

The batched GP notebook retains all 50 iterations and the
unchanged numerical acceptance criteria. Its per-cell
timeout is 1800 seconds, consistent with the successful
local baseline and migrated diagnostic runs. It runs
without concurrent notebook execution within its group.

Other public notebooks retain the original 600-second
per-cell timeout.

Personal fork coverage is retained as a GitHub artifact
rather than submitted to the upstream Codecov project.

Public compatibility CI and private native integration CI
are separate required qualification gates.

No upstream submission is authorized by these workflows.
