"""Acceptance tests for the native BoTorch optimizer contract."""

from copy import deepcopy
from types import SimpleNamespace
import warnings

import pytest
import torch
from botorch.exceptions import ModelFittingError, OptimizationWarning
from botorch.models import SingleTaskGP
from botorch.optim.core import OptimizationResult, OptimizationStatus
from gpytorch import ExactMarginalLogLikelihood

from xopt.generators.bayesian.models.native import fit_native_gp
from xopt.generators.bayesian.models.standard import StandardModelConstructor


@pytest.fixture(params=["cpu", "cuda"])
def mll(request):
    pytest.importorskip("torch_numerics")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=request.param)[:, None]
    model = SingleTaskGP(x, torch.sin(4 * x))
    return ExactMarginalLogLikelihood(model.likelihood, model).train()


def fake_result(objective, x, lo, hi, message):
    z = (x + 0.01).clamp(lo, hi).detach().requires_grad_(True)
    with torch.enable_grad():
        f = objective(z)
        (grad,) = torch.autograd.grad(f, z)
    return SimpleNamespace(
        x=z.detach(),
        fun=float(f.detach()),
        grad=grad,
        nit=3,
        success=message in ("PROJECTED_GRADIENT", "FUNCTION_REDUCTION"),
        message=message,
    )


@pytest.mark.parametrize(
    "message,status",
    [
        ("PROJECTED_GRADIENT", OptimizationStatus.SUCCESS),
        ("FUNCTION_REDUCTION", OptimizationStatus.SUCCESS),
        ("ITERATION_LIMIT", OptimizationStatus.STOPPED),
        ("LINE_SEARCH_FAILED", OptimizationStatus.FAILURE),
        ("NONFINITE", OptimizationStatus.FAILURE),
    ],
)
def test_native_result_warning_contract(mll, monkeypatch, message, status):
    import torch_numerics

    before = deepcopy(mll.state_dict())
    monkeypatch.setattr(
        torch_numerics,
        "minimize_lbfgsb",
        lambda objective, x, lo, hi, **kw: fake_result(objective, x, lo, hi, message),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", OptimizationWarning)
        result = fit_native_gp(mll)
    assert isinstance(result, OptimizationResult)
    assert result.status == status
    assert result.step == 3
    assert result.runtime >= 0
    assert result.message == message
    assert torch.isfinite(torch.tensor(result.fval, dtype=torch.float64))
    assert any(issubclass(w.category, OptimizationWarning) for w in caught) == (
        status == OptimizationStatus.FAILURE
    )
    if status == OptimizationStatus.FAILURE:
        for name, value in mll.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("persistent", [False, True])
def test_native_retry_and_rollback(mll, monkeypatch, persistent):
    import botorch.fit as fitting
    import torch_numerics

    before = deepcopy(mll.state_dict())
    calls = []
    resamples = []
    original_sample = fitting.sample_all_priors

    def sample(model):
        resamples.append(True)
        return original_sample(model)

    def solver(objective, x, lo, hi, **kwargs):
        calls.append(True)
        message = (
            "LINE_SEARCH_FAILED"
            if persistent or len(calls) == 1
            else "PROJECTED_GRADIENT"
        )
        return fake_result(objective, x, lo, hi, message)

    monkeypatch.setattr(fitting, "sample_all_priors", sample)
    monkeypatch.setattr(torch_numerics, "minimize_lbfgsb", solver)
    constructor = StandardModelConstructor(train_method="native_lbfgs")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if persistent:
            with pytest.raises(ModelFittingError):
                constructor._train_model(mll.model, mll)
        else:
            constructor._train_model(mll.model, mll)
    assert len(calls) == (5 if persistent else 2)
    assert len(resamples) == len(calls) - 1
    assert any(issubclass(w.category, OptimizationWarning) for w in caught)
    assert mll.training == persistent
    if persistent:
        for name, value in mll.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_native_exception_rollback(mll, monkeypatch):
    import torch_numerics

    before = deepcopy(mll.state_dict())

    def solver(objective, x, lo, hi, **kwargs):
        fake_result(objective, x, lo, hi, "PROJECTED_GRADIENT")
        raise RuntimeError("injected solver exception")

    monkeypatch.setattr(torch_numerics, "minimize_lbfgsb", solver)
    with pytest.raises(RuntimeError, match="injected solver exception"):
        fit_native_gp(mll)
    for name, value in mll.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("codes", [(1, 2), (1, -2), (1, -1), (1, -3), (1, 99)])
def test_batched_contract(mll, monkeypatch, codes):
    import torch_numerics

    x = mll.model.train_inputs[0]
    model = SingleTaskGP(x, torch.cat([torch.sin(4 * x), torch.cos(4 * x)], dim=-1))
    batch = ExactMarginalLogLikelihood(model.likelihood, model).train()
    before = deepcopy(batch.state_dict())

    def solver(objective, x, lo, hi, **kwargs):
        z = (x + 0.01).clamp(lo, hi).detach().requires_grad_(True)
        f = objective(z)
        (grad,) = torch.autograd.grad(f.sum(), z)
        return SimpleNamespace(
            x=z.detach(),
            fun=f.detach(),
            grad=grad,
            status=torch.tensor(codes, device=x.device),
            nit=torch.tensor([2, 3], device=x.device),
        )

    monkeypatch.setattr(torch_numerics, "minimize_batched", solver)
    expected = (
        OptimizationStatus.FAILURE
        if any(c not in (1, 2, -2) for c in codes)
        else OptimizationStatus.STOPPED
        if -2 in codes
        else OptimizationStatus.SUCCESS
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", OptimizationWarning)
        result = fit_native_gp(batch)
    assert result.status == expected
    assert result.step == 3
    assert any(issubclass(w.category, OptimizationWarning) for w in caught) == (
        expected == OptimizationStatus.FAILURE
    )
    if expected == OptimizationStatus.FAILURE:
        for name, value in batch.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("field", ["x", "fun", "grad"])
def test_nonfinite_success_rejected(mll, monkeypatch, field):
    import torch_numerics

    before = deepcopy(mll.state_dict())

    def solver(objective, x, lo, hi, **kwargs):
        result = fake_result(objective, x, lo, hi, "PROJECTED_GRADIENT")
        setattr(
            result,
            field,
            float("nan")
            if field == "fun"
            else torch.full_like(getattr(result, field), torch.nan),
        )
        return result

    monkeypatch.setattr(torch_numerics, "minimize_lbfgsb", solver)
    with pytest.warns(OptimizationWarning, match="invalid numerical result"):
        result = fit_native_gp(mll)
    assert result.status == OptimizationStatus.FAILURE
    for name, value in mll.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("field", ["x", "grad", "fun"])
@pytest.mark.parametrize("fault", ["dtype", "device", "shape"])
def test_batched_invalid_result(mll, monkeypatch, field, fault):
    import torch_numerics

    x = mll.model.train_inputs[0]
    model = SingleTaskGP(x, torch.cat([torch.sin(4 * x), torch.cos(4 * x)], dim=-1))
    batch = ExactMarginalLogLikelihood(model.likelihood, model).train()
    before = deepcopy(batch.state_dict())

    def solver(objective, x, lo, hi, **kwargs):
        z = (x + 0.01).clamp(lo, hi).detach().requires_grad_(True)
        f = objective(z)
        (grad,) = torch.autograd.grad(f.sum(), z)
        result = SimpleNamespace(
            x=z.detach(),
            fun=f.detach(),
            grad=grad,
            status=torch.ones(2, dtype=torch.int64, device=x.device),
            nit=torch.ones(2, dtype=torch.int64, device=x.device),
        )
        value = getattr(result, field)
        if fault == "dtype":
            value = value.float()
        elif fault == "device":
            value = value.to("cpu" if x.is_cuda else "meta")
        else:
            value = value[:1]
        setattr(result, field, value)
        return result

    monkeypatch.setattr(torch_numerics, "minimize_batched", solver)
    with pytest.warns(OptimizationWarning, match="invalid numerical result"):
        result = fit_native_gp(batch)
    assert result.status == OptimizationStatus.FAILURE
    for name, value in batch.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "kwargs",
    [{"callback": lambda *a: None}, {"timeout_sec": 1}, {"options": {"unknown": 1}}],
)
def test_unsupported_gp_controls(mll, kwargs):
    with pytest.raises(NotImplementedError):
        fit_native_gp(mll, **kwargs)


def test_closure_kwargs(mll, monkeypatch):
    import torch_numerics
    from botorch.optim.closures import get_loss_closure_with_grads

    from botorch.optim.utils import get_parameters

    parameters = get_parameters(mll, requires_grad=True)
    original = get_loss_closure_with_grads(mll, parameters=parameters)
    calls = []

    def closure(*, marker):
        calls.append(marker)
        return original()

    monkeypatch.setattr(
        torch_numerics,
        "minimize_lbfgsb",
        lambda objective, x, lo, hi, **kw: fake_result(
            objective, x, lo, hi, "PROJECTED_GRADIENT"
        ),
    )
    result = fit_native_gp(mll, closure=closure, closure_kwargs={"marker": 42})
    assert result.status == OptimizationStatus.SUCCESS
    assert calls == [42]


@pytest.mark.parametrize("field", ["x", "grad"])
@pytest.mark.parametrize("fault", ["dtype", "device", "shape"])
def test_scalar_invalid_result(mll, monkeypatch, field, fault):
    import torch_numerics

    before = deepcopy(mll.state_dict())

    def solver(objective, x, lo, hi, **kwargs):
        result = fake_result(objective, x, lo, hi, "PROJECTED_GRADIENT")
        value = getattr(result, field)
        if fault == "dtype":
            value = value.float()
        elif fault == "device":
            value = value.to("cpu" if x.is_cuda else "meta")
        else:
            value = value[:-1]
        setattr(result, field, value)
        return result

    monkeypatch.setattr(torch_numerics, "minimize_lbfgsb", solver)
    with pytest.warns(OptimizationWarning, match="invalid numerical result"):
        result = fit_native_gp(mll)
    assert result.status == OptimizationStatus.FAILURE
    for name, value in mll.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "config",
    [{"train_config": {"timeout": 1.0}}, {"train_kwargs": {"max_attempts": 2}}],
)
def test_native_constructor_unsupported_controls(mll, config):
    constructor = StandardModelConstructor(train_method="native_lbfgs", **config)
    with pytest.raises(NotImplementedError, match="timeout or train_kwargs"):
        constructor._train_model(mll.model, mll)
