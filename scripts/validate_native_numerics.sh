#!/usr/bin/env bash
# Run from the Xopt integration worktree, with xopt-numerics-dev active.
(
set -e
set -o pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
EVIDENCE="${EVIDENCE_DIR:-$HOME/phase7-evidence/native-validation-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$EVIDENCE"
exec > >(tee "$EVIDENCE/validation.log") 2>&1
python -m pip check
python - <<'PY'
import torch, torch_numerics, xopt
assert torch.cuda.is_available()
assert torch_numerics.__version__ == '0.1.0'
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(xopt.__file__, torch_numerics.__file__)
PY
python -m pip freeze > "$EVIDENCE/pip-freeze.txt"
export COVERAGE_FILE="$EVIDENCE/.coverage"
python -m pytest -o addopts='' -ra \
    xopt/tests/generators/bayesian/test_native_numerics.py \
    xopt/tests/generators/remote/test_http_generator.py::test_native_numerics_remote \
    --junitxml="$EVIDENCE/targeted.xml" | tee "$EVIDENCE/targeted.log"
python -m pytest -ra --cov-branch --cov-report="xml:$EVIDENCE/coverage.xml" \
    --junitxml="$EVIDENCE/regression.xml" | tee "$EVIDENCE/regression.log"
python -m ipykernel install --prefix "$EVIDENCE/jupyter" --name python3
export JUPYTER_PATH="$EVIDENCE/jupyter/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
unset SMOKE_TEST
python - "$EVIDENCE" <<'PY'
from pathlib import Path
import sys
p = Path('scripts/test_http_notebook.py').read_text()
assert 'env["SMOKE_TEST"] = "True"' in p
p = p.replace('env["SMOKE_TEST"] = "True"', 'env.pop("SMOKE_TEST", None)')
p = p.replace('--ExecutePreprocessor.timeout=600', '--ExecutePreprocessor.timeout=1800')
Path(sys.argv[1], 'http_runner.py').write_text(p)
PY
# Copy notebooks and their tracked neighboring assets to an isolated directory.
mkdir -p "$EVIDENCE/notebook-source" "$EVIDENCE/executed" "$EVIDENCE/notebook-logs"
cp -a docs/examples/. "$EVIDENCE/notebook-source/"
{ git ls-files '*.ipynb'; } | sort -u | grep -vE '(^|/)\.' > "$EVIDENCE/notebooks.txt"
printf 'notebook,status\n' > "$EVIDENCE/notebook-results.csv"
FAIL=0
while IFS= read -r NB; do
    COPY="$EVIDENCE/notebook-source/${NB#docs/examples/}"
    LOG="$EVIDENCE/notebook-logs/${NB//\//__}.log"
    RC=0
    if [[ "$NB" == */remote_generator/* ]]; then
        python "$EVIDENCE/http_runner.py" "$COPY" --runner python > "$LOG" 2>&1 || RC=$?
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
test "$FAIL" -eq 0 && test "$LINT" -eq 0
)
