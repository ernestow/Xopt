"""FP64 scientific acceptance, not performance benchmarking."""

from copy import deepcopy

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.optim.closures import get_loss_closure
from botorch.optim.fit import fit_gpytorch_mll_scipy
from botorch.optim.core import OptimizationStatus
from gpytorch import ExactMarginalLogLikelihood
from gpytorch.means import ConstantMean

from xopt.generators.bayesian.models.native import fit_native_gp
from xopt.generators.bayesian.upper_confidence_bound import (
    UpperConfidenceBoundGenerator,
)
from xopt.resources.testing import TEST_VOCS_BASE, TEST_VOCS_DATA


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    pytest.importorskip("torch_numerics")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def make_mll(x, y, **kwargs):
    model = SingleTaskGP(x, y, **kwargs)
    return ExactMarginalLogLikelihood(model.likelihood, model).train()


def loss(mll):
    with torch.no_grad():
        return get_loss_closure(mll)().detach()


def test_independent_gp_reference(device, monkeypatch):
    import torch_numerics

    original = torch_numerics.minimize_batched
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch_numerics, "minimize_batched", record)
    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device).unsqueeze(-1)
    y = torch.cat([torch.sin(4 * x), torch.cos(3 * x)], dim=-1)
    batch = make_mll(x, y)
    separate = [make_mll(x, y[:, i : i + 1]) for i in range(2)]
    # Copy the exact starting state, including output normalization buffers.
    for i, mll in enumerate(separate):
        state = mll.state_dict()
        for name, value in batch.state_dict().items():
            if (
                name in state
                and value.shape != state[name].shape
                and value.shape[:1] == (2,)
            ):
                value = value[i]
            if name in state and value.shape == state[name].shape:
                state[name] = value.clone()
        mll.load_state_dict(state)
    torch.testing.assert_close(
        loss(batch),
        torch.stack([loss(m).reshape(()) for m in separate]),
        atol=1e-8,
        rtol=1e-8,
    )
    reference = [deepcopy(m) for m in separate]
    opts = {"maxiter": 1000, "gtol": 1e-7, "ftol": 1e-12}
    result = fit_native_gp(batch, options=opts)
    assert calls, "Independent GP must use the batched solver"
    assert result.status in (OptimizationStatus.SUCCESS, OptimizationStatus.STOPPED)
    for m in separate:
        assert fit_native_gp(m, options=opts).status in (
            OptimizationStatus.SUCCESS,
            OptimizationStatus.STOPPED,
        )
    for m in reference:
        assert fit_gpytorch_mll_scipy(m, options=opts).status in (
            OptimizationStatus.SUCCESS,
            OptimizationStatus.STOPPED,
        )
    actual = loss(batch)
    expected = torch.stack([loss(m).reshape(()) for m in separate])
    scipy = torch.stack([loss(m).reshape(()) for m in reference])
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0)
    assert torch.all(actual <= scipy + 1e-6)


def test_shared_parameter_joint_fit(device, monkeypatch):
    import torch_numerics

    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device).unsqueeze(-1)
    y = torch.cat([torch.sin(4 * x), torch.cos(3 * x)], dim=-1)
    mll = make_mll(x, y, mean_module=ConstantMean().to(x))
    assert mll.model.mean_module.raw_constant.ndim == 0
    before = loss(mll).sum()
    reference = deepcopy(mll)

    def forbidden(*args, **kwargs):
        raise AssertionError("Shared parameter must use joint solver")

    monkeypatch.setattr(torch_numerics, "minimize_batched", forbidden)
    from botorch.fit import fit_gpytorch_mll

    torch.manual_seed(123)
    attempts = []

    def native_optimizer(*args, **kwargs):
        result = fit_native_gp(*args, **kwargs)
        attempts.append(result)
        return result

    fitted = fit_gpytorch_mll(
        mll,
        optimizer=native_optimizer,
        optimizer_kwargs={"options": {"maxiter": 1000}},
    )

    assert fitted is mll
    assert not mll.training
    assert attempts
    assert attempts[-1].status in (
        OptimizationStatus.SUCCESS,
        OptimizationStatus.STOPPED,
    )

    mll.train()
    after = loss(mll).sum()
    assert torch.isfinite(after)
    assert after <= before + 1e-8
    torch.manual_seed(123)
    scipy_attempts = []

    def scipy_optimizer(mll, **kwargs):
        from botorch.optim.closures import get_loss_closure_with_grads
        from botorch.optim.utils import get_parameters

        parameters = get_parameters(mll, requires_grad=True)
        kwargs["closure"] = get_loss_closure_with_grads(mll, parameters=parameters)
        result = fit_gpytorch_mll_scipy(mll, **kwargs)
        scipy_attempts.append(result)
        return result

    fit_gpytorch_mll(
        reference,
        optimizer=scipy_optimizer,
        optimizer_kwargs={"options": {"maxiter": 1000}},
    )
    reference.train()
    expected = loss(reference).sum()
    print(
        f"shared GP {device}: native={after.item():.12g}, scipy={expected.item():.12g}, "
        f"attempts={len(attempts)}/{len(scipy_attempts)}"
    )
    assert scipy_attempts
    assert torch.isfinite(expected)
    assert after <= expected + 1e-6

    assert all(
        p.dtype == torch.float64 and p.device.type == device for p in mll.parameters()
    )


def test_generator_fixed_feature_and_constraint(device, monkeypatch):
    torch.manual_seed(123)
    gen = UpperConfidenceBoundGenerator(
        vocs=deepcopy(TEST_VOCS_BASE),
        fixed_features={"x2": 5.0},
        use_cuda=device == "cuda",
        numerical_optimizer={"name": "native_LBFGS", "n_restarts": 8},
        gp_constructor={"name": "standard", "train_method": "native_lbfgs"},
    )
    gen.add_data(deepcopy(TEST_VOCS_DATA))
    original = type(gen).propose_candidates
    verified = []

    def verify(self, model, n_candidates):
        assert all(
            p.dtype == torch.float64 and p.device.type == device
            for p in model.parameters()
        )
        candidate = original(self, model, n_candidates)
        assert candidate.dtype == torch.float64 and candidate.device.type == device
        assert torch.isfinite(candidate).all()
        verified.append(True)
        return candidate

    monkeypatch.setattr(type(gen), "propose_candidates", verify)
    candidate = gen.generate(1)[0]
    assert verified
    assert candidate["x2"] == 5.0
    assert 0 <= candidate["x1"] <= 1


def test_ambiguous_shared_parameter_shape(device, monkeypatch):
    import torch_numerics
    from gpytorch.means import LinearMean

    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device)[:, None]
    x = torch.cat([x, x.square()], dim=-1)
    y = torch.cat([torch.sin(4 * x[:, :1]), torch.cos(3 * x[:, :1])], dim=-1)
    mean = LinearMean(input_size=2, bias=False).to(x)
    mll = make_mll(x, y, mean_module=mean)
    assert mean.weights.shape[0] == 2
    assert mll.model._aug_batch_shape == torch.Size([2])
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("Shared weights cannot be split into independent rows")

    def joint(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("joint route verified")

    monkeypatch.setattr(torch_numerics, "minimize_batched", forbidden)
    monkeypatch.setattr(torch_numerics, "minimize_lbfgsb", joint)
    with pytest.raises(RuntimeError, match="joint route verified"):
        fit_native_gp(mll)
    assert calls == [True]
