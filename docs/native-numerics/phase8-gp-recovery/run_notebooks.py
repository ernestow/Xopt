"""Run the complete Xopt CI notebook discovery set in a disposable copy."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HTTP = {
    "http_generator_bax.ipynb",
    "http_generator_ucb.ipynb",
    "http_generator_custom_model.ipynb",
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def copy_tree(repo, target):
    names = git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for name in sorted(set(os.fsdecode(n) for n in names.split(b"\0") if n)):
        source = repo / name
        dest = target / name
        if source.is_file() and not source.is_symlink():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)


def check_environment(xopt, bax, numerics):
    import inspect

    import bax_algorithms
    import botorch
    import gpytorch
    import numpy
    import scipy
    import torch
    import torch_numerics
    import xopt as xopt_module

    expected = (
        (xopt_module, xopt),
        (bax_algorithms, bax),
        (torch_numerics, numerics),
    )
    for module, path in expected:
        actual = Path(inspect.getfile(module)).resolve()
        if not actual.is_relative_to(path):
            raise RuntimeError(f"Wrong module: {actual}, expected under {path}")
    versions = (
        torch.__version__,
        numpy.__version__,
        scipy.__version__,
        botorch.__version__,
        gpytorch.__version__,
    )
    if versions != ("2.14.1+cu130", "2.5.3", "1.18.1", "0.18.1", "1.15.2"):
        raise RuntimeError(f"Unexpected versions: {versions}")
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA on qualification workstation")
    print("Qualified versions:", versions, flush=True)


def run(cmd, cwd, env, log):
    print("Running:", " ".join(map(str, cmd)), flush=True)
    with log.open("w") as stream:
        return subprocess.run(
            ["timeout", "--signal=TERM", "--kill-after=30s", "3600", *cmd],
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("xopt", "bax", "numerics", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    a = parser.parse_args()
    xopt, bax, numerics, base = (
        p.resolve() for p in (a.xopt, a.bax, a.numerics, a.out)
    )
    if os.environ.get("CONDA_DEFAULT_ENV") != "xopt-numerics-dev":
        raise RuntimeError("Activate xopt-numerics-dev first")
    check_environment(xopt, bax, numerics)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (bax, xopt, numerics))),
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        REQUIRE_NATIVE_NUMERICS="1",
        SMOKE_TEST="True",
    )
    for key in (
        "XOPT_HTTP_GENERATOR_TOKEN",
        "XOPT_TOKEN_FILE",
        "XOPT_HTTP_URL",
        "XOPT_REMOTE_URL",
    ):
        env.pop(key, None)
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="phase8-closeout-notebooks-", dir=base))
    os.chmod(out, 0o700)
    print("Evidence directory:", out, flush=True)
    (out / "revisions.json").write_text(
        json.dumps(
            {
                key: git(repo, "rev-parse", "HEAD").decode().strip()
                for key, repo in (("xopt", xopt), ("bax", bax), ("numerics", numerics))
            },
            indent=2,
        )
        + "\n"
    )
    passed = False
    try:
        with tempfile.TemporaryDirectory(prefix="phase8-notebook-copy-") as tmp:
            work = Path(tmp) / "xopt"
            copy_tree(xopt, work)
            kernel = Path(tmp) / "kernel"
            env["JUPYTER_PATH"] = str(kernel / "share/jupyter")
            env["JUPYTER_CONFIG_DIR"] = str(Path(tmp) / "jupyter-config")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ipykernel",
                    "install",
                    "--prefix",
                    str(kernel),
                    "--name",
                    "python3",
                ],
                env=env,
                check=True,
            )
            # The existing HTTP helper uses an isolated temporary directory.
            # On this disposable copy only, retain its executed notebook as well.
            helper = work / "scripts/test_http_notebook.py"
            original = helper.read_text()
            marker = "                return result.returncode"
            if original.count(marker) != 1:
                raise RuntimeError("Unexpected HTTP notebook helper")
            helper.write_text(
                original.replace(
                    marker,
                    "                if (Path(tmp) / notebook.name).is_file():\n"
                    "                    import shutil\n"
                    "                    shutil.copy2(Path(tmp) / notebook.name, os.environ['PHASE8_EXECUTED'])\n"
                    + marker,
                )
            )
            notebooks = sorted(
                p.relative_to(work)
                for p in work.rglob("*.ipynb")
                if not any(part.startswith(".") for part in p.relative_to(work).parts)
            )
            if not notebooks:
                raise RuntimeError("No notebooks discovered")
            (out / "notebook-inventory.txt").write_text(
                "".join(f"{p}\n" for p in notebooks)
            )
            stats = out / "notebook-status.tsv"
            stats.write_text("notebook\treturn_code\tseconds\texecuted_artifact\n")
            for rel in notebooks:
                started = time.monotonic()
                dest = out / "executed" / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                log = out / "logs" / rel.with_suffix(".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                if rel.name in HTTP and rel.parent.name == "remote_generator":
                    env["PHASE8_EXECUTED"] = str(dest)
                    cmd = [
                        sys.executable,
                        str(helper),
                        str(rel),
                        "--runner",
                        "python",
                        "--timeout",
                        "600",
                    ]
                else:
                    cmd = [
                        sys.executable,
                        "-m",
                        "jupyter",
                        "nbconvert",
                        "--to",
                        "notebook",
                        "--execute",
                        str(rel),
                        "--output",
                        rel.name,
                        "--output-dir",
                        str(dest.parent),
                        "--ExecutePreprocessor.kernel_name=python3",
                        "--ExecutePreprocessor.timeout=600",
                    ]
                rc = run(cmd, work, env, log)
                if rc == 0 and not dest.is_file():
                    rc = 99
                with stats.open("a") as stream:
                    stream.write(
                        f"{rel}\t{rc}\t{time.monotonic() - started:.2f}\t{dest.is_file()}\n"
                    )
                print(f"{rel}: {'PASS' if rc == 0 else 'FAIL'}", flush=True)
            rows = stats.read_text().splitlines()[1:]
            passed = len(rows) == len(notebooks) and all(
                row.split("\t")[1] == "0" for row in rows
            )
        # Lint without modifying source. The prior gate covers numerical files;
        # this checks the newly changed runner and companion notebook.
        lint_files = [
            (xopt, ["docs/native-numerics/phase8-gp-recovery/run_notebooks.py"]),
            (bax, ["docs/native-numerics/patch2/native_dispatch.ipynb"]),
        ]
        for repo, files in lint_files:
            log = out / f"lint-{repo.name}.log"
            rc = run([sys.executable, "-m", "ruff", "check", *files], repo, env, log)
            passed = passed and rc == 0
    finally:
        (out / "return-code.txt").write_text("0\n" if passed else "1\n")
        manifest = out / "SHA256SUMS"
        manifest.write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(out)}\n"
                for p in sorted(out.rglob("*"))
                if p.is_file() and p != manifest
            )
        )
        archive = shutil.make_archive(
            str(out), "gztar", root_dir=out.parent, base_dir=out.name
        )
        print("Evidence archive:", archive, flush=True)
        print(
            "SHA256:",
            hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
            flush=True,
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
