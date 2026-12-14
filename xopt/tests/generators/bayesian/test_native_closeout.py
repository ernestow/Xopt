"""Focused Phase 7 acceptance; no timing or performance assertions."""

import sys
from copy import deepcopy

import pandas as pd
import pytest
import torch
from botorch.acquisition import UpperConfidenceBound
from botorch.models import SingleTaskGP
from botorch.optim.closures import get_loss_closure
from botorch.optim.core import OptimizationStatus
from botorch.optim.fit import fit_gpytorch_mll_scipy
from gpytorch import ExactMarginalLogLikelihood

from xopt.generators.bayesian.models.approximate import ApproximateModelConstructor
from xopt.generators.bayesian.models.native import fit_native_gp
from xopt.generators.bayesian.models.standard import (
    StandardModelConstructor,
)
from xopt.generators.bayesian.models.time_dependent import TimeDependentModelConstructor
from xopt.numerical_optimizer import LBFGSOptimizer, NativeLBFGSOptimizer


@pytest.mark.parametrize(
    "constructor",
    [
        ApproximateModelConstructor,
        TimeDependentModelConstructor,
    ],
)
def test_unqualified_constructor(constructor):
    with pytest.raises(ValueError, match="only StandardModelConstructor"):
        constructor(train_method="native_lbfgs")


def make_mll():
    x = torch.linspace(0, 1, 12, dtype=torch.float64)[:, None]
    model = SingleTaskGP(x, torch.sin(4 * x))
    return ExactMarginalLogLikelihood(model.likelihood, model).train()


def test_missing_native_dependency(monkeypatch):
    mll = make_mll()
    # Simulate an unavailable package even when earlier tests
    # have already imported its adapter submodules.
    modules = {
        name
        for name in sys.modules
        if name == "torch_numerics" or name.startswith("torch_numerics.")
    }
    modules.update(
        {
            "torch_numerics",
            "torch_numerics.adapters",
            "torch_numerics.adapters.botorch",
        }
    )
    for name in sorted(modules):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match="requires torch_numerics"):
        fit_native_gp(mll)
    with pytest.raises(ImportError, match="requires torch_numerics"):
        NativeLBFGSOptimizer().optimize(
            None, torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        )


@pytest.mark.parametrize("case", ["model", "buffer", "loss", "gradient", "device"])
def test_gp_precision_rejection(case):
    pytest.importorskip("torch_numerics")
    mll = make_mll()
    if case == "model":
        mll.float()
    elif case == "buffer":
        mll.register_buffer("invalid_precision", torch.ones(1, dtype=torch.float32))
    elif case == "device":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        mll.register_buffer(
            "invalid_device", torch.ones(1, dtype=torch.float64, device="cuda")
        )

    def closure():
        params = [p for p in mll.parameters() if p.requires_grad]
        return (
            torch.ones((), dtype=torch.float32 if case == "loss" else torch.float64),
            [
                torch.ones_like(p).float() if case == "gradient" else torch.ones_like(p)
                for p in params
            ],
        )

    with pytest.raises(ValueError, match="FP64"):
        fit_native_gp(mll, closure=closure)


@pytest.mark.parametrize("case", ["bounds", "starts", "device"])
def test_acquisition_precision_rejection(case):
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    starts = bounds.new_tensor([[[0.2]]])
    if case == "bounds":
        bounds = bounds.float()
    elif case == "starts":
        starts = starts.float()
    else:
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        starts = starts.cuda()
    with pytest.raises(ValueError, match="FP64"):
        NativeLBFGSOptimizer().optimize(None, bounds, batch_initial_conditions=starts)


def fixture_model():
    x = torch.linspace(0, 1, 24, dtype=torch.float64)
    y = ((torch.arange(24) * 7) % 24).double() / 23
    data = pd.DataFrame(
        {
            "x": x.numpy(),
            "y": y.numpy(),
            "f": (torch.sin(3 * x) + y * y).numpy(),
            "g": (torch.cos(2 * y) + x).numpy(),
            "c": (x + y - 1).numpy(),
        }
    )
    return StandardModelConstructor(train_model=False).build_model(
        ["x", "y"], ["f", "g", "c"], data, input_bounds={"x": [0, 1], "y": [0, 1]}
    )


def nll(mll):
    mll.train()
    with torch.no_grad():
        return get_loss_closure(mll)().detach().cpu()


def fit(model, device, native):
    model = deepcopy(model).to(device=device, dtype=torch.float64)
    mll = ExactMarginalLogLikelihood(model.likelihood, model).train()
    solver = fit_native_gp if native else fit_gpytorch_mll_scipy
    result = solver(mll, options={"maxiter": 1000, "gtol": 1e-7, "ftol": 1e-12})
    assert result.status in (OptimizationStatus.SUCCESS, OptimizationStatus.STOPPED)
    return model, nll(mll)


def test_xopt_model_reference():
    pytest.importorskip("torch_numerics")
    for model in fixture_model().models:
        _, ref = fit(model, "cpu", False)
        cpu, actual = fit(model, "cpu", True)
        assert actual <= ref + 1e-6
        if torch.cuda.is_available():
            gpu, other = fit(model, "cuda", True)
            torch.testing.assert_close(actual, other, atol=1e-8, rtol=0)
            for p, q in zip(cpu.parameters(), gpu.parameters()):
                torch.testing.assert_close(p, q.cpu(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_gp_acquisition_reference(device):
    pytest.importorskip("torch_numerics")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model, _ = fit(fixture_model().models[0], device, True)
    model.eval()
    acq = UpperConfidenceBound(model, beta=0.2)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64, device=device)
    starts = bounds.new_tensor([[[0.2, 0.3]], [[0.8, 0.7]], [[0.5, 0.5]], [[0.1, 0.9]]])
    ref = LBFGSOptimizer(n_restarts=4, max_time=None).optimize(
        acq, bounds, batch_initial_conditions=starts.clone()
    )
    actual = NativeLBFGSOptimizer(n_restarts=4).optimize(
        acq, bounds, batch_initial_conditions=starts.clone()
    )
    with torch.no_grad():
        assert acq(actual) >= acq(ref) - 1e-6


@pytest.mark.parametrize(
    "case", ["candidate_dtype", "value_dtype", "candidate_device", "value_device"]
)
def test_acquisition_return_precision(monkeypatch, case):
    pytest.importorskip("torch_numerics")
    if case.endswith("device") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    candidates = bounds.new_tensor([[[0.5]]])
    values = bounds.new_tensor([1.0])
    if case == "candidate_dtype":
        candidates = candidates.float()
    elif case == "value_dtype":
        values = values.float()
    elif case == "candidate_device":
        candidates = candidates.cuda()
    else:
        values = values.cuda()
    monkeypatch.setattr(
        "xopt.numerical_optimizer.optimize_acqf", lambda **kw: (candidates, values)
    )
    with pytest.raises(RuntimeError, match="unexpected dtype or device"):
        NativeLBFGSOptimizer().optimize(None, bounds)


def test_cpu_cuda_acquisition_agreement():
    pytest.importorskip("torch_numerics")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model, _ = fit(fixture_model().models[0], "cpu", True)
    model.eval()
    scores = []
    for device in ("cpu", "cuda"):
        acq = UpperConfidenceBound(deepcopy(model).to(device), beta=0.2)
        for name, tensor in acq.named_buffers():
            if tensor.device.type != device:
                print("Acquisition buffer before migration:", name, tensor.device)
        acq = acq.to(device=device, dtype=torch.float64)
        bounds = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64, device=device
        )
        starts = bounds.new_tensor(
            [[[0.2, 0.3]], [[0.8, 0.7]], [[0.5, 0.5]], [[0.1, 0.9]]]
        )
        candidate = NativeLBFGSOptimizer(n_restarts=4).optimize(
            acq, bounds, batch_initial_conditions=starts
        )
        with torch.no_grad():
            scores.append(acq(candidate).cpu())
    torch.testing.assert_close(*scores, atol=1e-8, rtol=0)
