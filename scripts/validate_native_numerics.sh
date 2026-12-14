#!/usr/bin/env bash
# Run from the Xopt integration worktree, with xopt-numerics-dev active.
(
set -e
set -o pipefail
CPU_ONLY=0
if [[ ${1:-} == --cpu-only ]]; then
    CPU_ONLY=1
    export CUDA_VISIBLE_DEVICES=""
    shift
fi
test "$#" -eq 0
export CPU_ONLY
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
EVIDENCE="${EVIDENCE_DIR:-$HOME/phase7-evidence/native-validation-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$EVIDENCE"
exec > >(tee "$EVIDENCE/validation.log") 2>&1
test -z "$(git status --porcelain)"
git rev-parse HEAD > "$EVIDENCE/xopt-revision.txt"
export REQUIRE_NATIVE_NUMERICS=1
export PYTHONFAULTHANDLER=1
REGRESSION_TIMEOUT=${REGRESSION_TIMEOUT:-3600}
python -m pip check
python - <<'PY'
import os
import torch, torch_numerics, xopt
assert os.environ["CPU_ONLY"] == "1" or torch.cuda.is_available()
assert torch_numerics.__version__ == '0.1.0'
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
print(xopt.__file__, torch_numerics.__file__)
PY
python -m pip freeze > "$EVIDENCE/pip-freeze.txt"
python -m torch.utils.collect_env > "$EVIDENCE/torch-environment.txt"
FROZEN=$(python -c 'import torch_numerics; from pathlib import Path; print(Path(torch_numerics.__file__).resolve().parent.parent)')
test "$(git -C "$FROZEN" rev-parse HEAD)" = 0de8311a44347d660c359ad95742f82c96551a52
test -z "$(git -C "$FROZEN" status --porcelain)"
export EXPECTED_LIBRARY="$FROZEN/torch_numerics/__init__.py"
DEVICES=(cpu)
LIB_ARGS=()
if (( CPU_ONLY == 0 )); then DEVICES+=(cuda); LIB_ARGS+=(--require-cuda); fi
for DEVICE in "${DEVICES[@]}"; do
    python "$FROZEN/integration_examples/record_provenance.py" "$FROZEN" --device "$DEVICE" > "$EVIDENCE/provenance-$DEVICE.json"
done
(cd "$EVIDENCE"; python "$FROZEN/integration_examples/qualify_library.py" "${LIB_ARGS[@]}") | tee "$EVIDENCE/library-qualification.log"

export COVERAGE_FILE="$EVIDENCE/.coverage"
timeout --signal=TERM --kill-after=30s 1800 python -m pytest -o addopts='' -ra \
    xopt/tests/generators/bayesian/test_native_fitting_contract.py \
    xopt/tests/generators/bayesian/test_native_numerics.py \
    xopt/tests/generators/bayesian/test_native_scientific.py \
    xopt/tests/generators/bayesian/test_native_closeout.py \
    xopt/tests/generators/bayesian/test_native_final_guards.py \
    xopt/tests/generators/bayesian/test_native_constructor_acceptance.py \
    xopt/tests/generators/external/test_aposmm.py \
    xopt/tests/generators/remote/test_http_generator.py::test_native_cuda_http_server \
    xopt/tests/generators/remote/test_http_generator.py::test_train_config_http_roundtrip \
    xopt/tests/generators/remote/test_http_generator.py::test_native_numerics_remote \
    --junitxml="$EVIDENCE/targeted.xml" | tee "$EVIDENCE/targeted.log"
timeout --signal=TERM --kill-after=30s "$REGRESSION_TIMEOUT" python -m pytest -o faulthandler_timeout=300 -ra --cov-branch --cov-report="xml:$EVIDENCE/coverage.xml" \
    --junitxml="$EVIDENCE/regression.xml" | tee "$EVIDENCE/regression.log"
CUDA_VISIBLE_DEVICES="" timeout --signal=TERM --kill-after=30s 600 python -m pytest -o addopts='' -ra \
    xopt/tests/test_pydantic.py::test_decode_torch_module_maps_cuda_tensors_to_cpu \
    xopt/tests/generators/remote/test_http_generator.py::test_pull_maps_cuda_model_to_cpu \
    --junitxml="$EVIDENCE/cpu-client.xml" | tee "$EVIDENCE/cpu-client.log"
python -m coverage combine --append "$EVIDENCE" || test -f "$EVIDENCE/.coverage"
python -m coverage xml -o "$EVIDENCE/coverage.xml"
python -m ipykernel install --prefix "$EVIDENCE/jupyter" --name python3
export JUPYTER_PATH="$EVIDENCE/jupyter/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
unset SMOKE_TEST
# Copy notebooks and their tracked neighboring assets to an isolated directory.
mkdir -p "$EVIDENCE/notebook-source" "$EVIDENCE/executed" "$EVIDENCE/notebook-logs"
cp -a docs/examples/. "$EVIDENCE/notebook-source/"
{ git ls-files '*.ipynb'; } | sort -u | grep -vE '(^|/)\.' > "$EVIDENCE/notebooks.txt"
printf 'notebook,status\n' > "$EVIDENCE/notebook-results.csv"
FAIL=0
while IFS= read -r NB; do
    [[ "$NB" == docs/examples/* ]]
    COPY="$EVIDENCE/notebook-source/${NB#docs/examples/}"
    LOG="$EVIDENCE/notebook-logs/${NB//\//__}.log"
    RC=0
    if [[ "$NB" == */remote_generator/* ]]; then
        python scripts/test_http_notebook.py "$COPY" --runner python --full --timeout 1800 > "$LOG" 2>&1 || RC=$?
    else
        DEST="$EVIDENCE/executed/$(dirname "$NB")"
        mkdir -p "$DEST"
        python -m jupyter nbconvert --to notebook --execute "$COPY" --output-dir "$DEST" --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=1800 > "$LOG" 2>&1 || RC=$?
    fi
    printf '%s,%s\n' "$NB" "$RC" | tee -a "$EVIDENCE/notebook-results.csv"
    if (( RC != 0 )); then FAIL=$((FAIL+1)); tail -n 30 "$LOG"; fi
done < "$EVIDENCE/notebooks.txt"
LINT=0
pre-commit run --all-files --show-diff-on-failure 2>&1 | tee "$EVIDENCE/lint.log" || LINT=$?
git status --short --branch
printf 'Notebook failures: %s\nLint return code: %s\nEvidence: %s\n' "$FAIL" "$LINT" "$EVIDENCE"
test "$FAIL" -eq 0
test "$LINT" -eq 0
test -z "$(git status --porcelain)"
)
