"""Replay the captured 11 observations with the exact BAX covariance structure."""

import argparse
from pathlib import Path
import json
import logging
import math

import pandas as pd
import torch
from botorch.optim.closures import get_loss_closure
from gpytorch.kernels import MaternKernel, PolynomialKernel, ScaleKernel

from xopt.generators.bayesian.models import native
from xopt.generators.bayesian.models.standard import StandardModelConstructor


def run(mode, device, data):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(3)
    covars = {
        name: ScaleKernel(
            MaternKernel(ard_num_dims=1, active_dims=[0], lengthscale_prior=None)
            * PolynomialKernel(power=2, active_dims=[1])
        )
        for name in ("xrms_sq", "yrms_sq")
    }
    initial, final, faults = [], [], []
    original = StandardModelConstructor._train_model
    original_closure = native.get_loss_closure_with_grads

    def capture_closure(mll, *args, **kwargs):
        closure = original_closure(mll, *args, **kwargs)

        def wrapped(*a, **k):
            try:
                return closure(*a, **k)
            except Exception as exc:
                faults.append(
                    {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "raw_parameters": {
                            name: [
                                float(v) if math.isfinite(float(v)) else str(float(v))
                                for v in p.detach().flatten()
                            ]
                            for name, p in mll.named_parameters()
                        },
                    }
                )
                raise

        return wrapped

    def loss(mll):
        mll.train()
        with torch.no_grad():
            nll = get_loss_closure(mll)()
        assert nll.dtype == torch.float64 and nll.device.type == device
        assert nll.numel() == 1 and torch.isfinite(nll).all()
        return float(nll)

    def train(self, model, mll):
        initial.append(loss(mll))
        result = original(self, model, mll)
        assert not result.training, "Untrained model returned"
        final.append(loss(mll))
        mll.eval()
        return result

    StandardModelConstructor._train_model = train
    native.get_loss_closure_with_grads = capture_closure
    report = {
        "mode": mode,
        "device": device,
        "initial_nll": initial,
        "final_nll": final,
        "native_closure_faults": faults if mode != "scipy" else None,
    }
    try:
        constructor = StandardModelConstructor(
            covar_modules=covars,
            use_low_noise_prior=True,
            train_method="lbfgs" if mode == "scipy" else "native_lbfgs",
        )
        fitted = constructor.build_model(
            ["x0", "x1"],
            ["xrms_sq", "yrms_sq"],
            data,
            input_bounds={"x0": [-1, 0.5], "x1": [-5, 5]},
            dtype=torch.float64,
            device=device,
        )
        assert all(not m.training for m in fitted.models)
        assert all(
            p.dtype == torch.float64
            and p.device.type == device
            and torch.isfinite(p).all()
            for p in fitted.parameters()
        )
        with torch.no_grad():
            prediction = fitted.posterior(
                torch.tensor(
                    [[0.0, 0.0], [0.2, 1.0]], dtype=torch.float64, device=device
                )
            )
        for v in (prediction.mean, prediction.variance):
            assert v.dtype == torch.float64 and v.device.type == device
            assert torch.isfinite(v).all()
        assert len(initial) == len(final) == 2
        assert all(f <= i + 1e-6 for i, f in zip(initial, final, strict=True))
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", exception=type(exc).__name__, message=str(exc))
    finally:
        StandardModelConstructor._train_model = original
        native.get_loss_closure_with_grads = original_closure
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["baseline", "native", "scipy"])
    p.add_argument("observations", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    assert torch.cuda.is_available()
    data = pd.read_csv(a.observations)
    assert len(data) == 11
    reports = [run(a.mode, d, data) for d in ("cpu", "cuda")]
    a.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    for r in reports:
        print(
            r["device"],
            r["status"],
            r["initial_nll"],
            r["final_nll"],
            "closure exceptions:",
            (
                len(r["native_closure_faults"])
                if r["native_closure_faults"] is not None
                else "not instrumented"
            ),
        )
    # Baseline replay is diagnostic: the full failed adaptive notebook is the
    # original reproducer. A fresh fit on the same data may take another path.
    if a.mode == "native":
        assert all(r["status"] == "passed" for r in reports)
