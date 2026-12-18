"""Regression for typed GP numerical failures escaped during Phase 8 CUDA BAX."""

from copy import deepcopy

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.optim.core import OptimizationStatus
from gpytorch import ExactMarginalLogLikelihood
from linear_operator.utils.errors import NanError, NotPSDError

from xopt.generators.bayesian.models import native


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    pytest.importorskip("torch_numerics")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def make_mll(device, batch=False):
    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device)[:, None]
    y = torch.cat([x.sin(), x.cos()], dim=-1) if batch else x.sin()
    model = SingleTaskGP(x, y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model).train()
    p = model.mean_module.raw_constant
    with torch.no_grad():
        p.zero_()
    return mll, p


def check_rollback(mll, baseline):
    for key, value in mll.state_dict().items():
        torch.testing.assert_close(value, baseline[key], atol=0, rtol=0)
    assert all(p.grad is None for p in mll.parameters())


@pytest.mark.parametrize("error", [NanError, NotPSDError])
def test_real_line_search_recovers(device, error):
    mll, p = make_mll(device)
    visited = []

    def closure():
        visited.append(float(p.detach()))
        if visited[-1] > 0.75:
            raise error("injected invalid covariance at trial")
        return (p - 0.6).square(), (2 * (p.detach() - 0.6),)

    result = native.fit_native_gp(
        mll, parameters={"model.mean_module.raw_constant": p}, closure=closure
    )
    assert result.status == OptimizationStatus.SUCCESS
    assert "rejected" in result.message
    assert visited[0] == 0.0 and any(v > 0.75 for v in visited)
    assert result.fval <= 1e-12
    torch.testing.assert_close(p, torch.full_like(p, 0.6), atol=1e-6, rtol=0)
    assert all(q.grad is None for q in mll.parameters())


@pytest.mark.parametrize("error", [NanError, NotPSDError])
def test_invalid_initial_point_propagates(device, error):
    mll, p = make_mll(device)
    baseline = deepcopy(mll.state_dict())

    def closure():
        raise error("invalid initial covariance")

    with pytest.raises(error, match="initial covariance"):
        native.fit_native_gp(
            mll, parameters={"model.mean_module.raw_constant": p}, closure=closure
        )
    check_rollback(mll, baseline)


def test_unrelated_exception_not_swallowed(device):
    mll, p = make_mll(device)
    baseline = deepcopy(mll.state_dict())
    calls = []

    def closure():
        calls.append(True)
        if len(calls) > 1:
            raise RuntimeError("unrelated implementation failure")
        return (p - 0.6).square(), (2 * (p.detach() - 0.6),)

    with pytest.raises(RuntimeError, match="unrelated implementation"):
        native.fit_native_gp(
            mll, parameters={"model.mean_module.raw_constant": p}, closure=closure
        )
    assert len(calls) == 2
    check_rollback(mll, baseline)


def test_no_valid_trial_fails_and_rolls_back(device):
    from botorch.exceptions import OptimizationWarning

    mll, p = make_mll(device)
    baseline = deepcopy(mll.state_dict())
    calls = []

    def closure():
        calls.append(True)
        if len(calls) > 1:
            raise NanError("all trials invalid")
        return (p - 0.6).square(), (2 * (p.detach() - 0.6),)

    with pytest.warns(OptimizationWarning, match="LINE_SEARCH_FAILED"):
        result = native.fit_native_gp(
            mll, parameters={"model.mean_module.raw_constant": p}, closure=closure
        )
    assert result.status == OptimizationStatus.FAILURE
    assert "rejected" in result.message and len(calls) > 1
    check_rollback(mll, baseline)


def test_batched_trial_recovery(device, monkeypatch):
    mll, p = make_mll(device, batch=True)
    target = p.new_tensor([0.6, 0.3]).reshape_as(p)
    rejected = []

    def forward():
        if bool((p > 0.75).any()):
            rejected.append(True)
            raise NanError("one invalid covariance in the batch")
        return (p - target).square().reshape(2, -1).sum(dim=1)

    monkeypatch.setattr(native, "get_loss_closure", lambda _: forward)
    result = native.fit_native_gp(
        mll, parameters={"model.mean_module.raw_constant": p}
    )
    assert result.status == OptimizationStatus.SUCCESS
    assert rejected and "rejected" in result.message
    torch.testing.assert_close(p, target, atol=1e-6, rtol=0)


def test_batched_invalid_start_propagates(device, monkeypatch):
    mll, p = make_mll(device, batch=True)
    baseline = deepcopy(mll.state_dict())

    def forward():
        raise NanError("initial batch covariance")

    monkeypatch.setattr(native, "get_loss_closure", lambda _: forward)
    with pytest.raises(NanError, match="initial batch covariance"):
        native.fit_native_gp(mll, parameters={"model.mean_module.raw_constant": p})
    check_rollback(mll, baseline)
