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


def test_independent_gp_reference(device):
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
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=0)
    torch.testing.assert_close(actual, scipy, atol=2e-3, rtol=0)


def test_shared_parameter_joint_fit(device, monkeypatch):
    import torch_numerics

    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device).unsqueeze(-1)
    y = torch.cat([torch.sin(4 * x), torch.cos(3 * x)], dim=-1)
    mll = make_mll(x, y, mean_module=ConstantMean().to(x))
    assert mll.model.mean_module.raw_constant.ndim == 0
    before = loss(mll).sum()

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
