"""Functional qualification of opt-in native optimizers."""

import pytest
import torch
from botorch.acquisition import AcquisitionFunction
from botorch.models import SingleTaskGP
from gpytorch import ExactMarginalLogLikelihood

from xopt.generators.bayesian.models.standard import (
    LBFGSNumericalOptimizerConfig,
    StandardModelConstructor,
)
from xopt.generators.bayesian.upper_confidence_bound import (
    UpperConfidenceBoundGenerator,
)
from xopt.numerical_optimizer import NativeLBFGSOptimizer
from xopt.resources.test_functions.sinusoid_1d import sinusoid_vocs


class Quadratic(AcquisitionFunction):
    def __init__(self):
        super().__init__(model=None)

    def forward(self, x):
        return -((x - 0.25) ** 2).sum(dim=(-1, -2))


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    pytest.importorskip("torch_numerics")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_native_acquisition(device):
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64, device=device)
    starts = bounds.new_tensor([[[0.1]], [[0.9]]])
    result = NativeLBFGSOptimizer(n_restarts=2).optimize(
        Quadratic(), bounds, batch_initial_conditions=starts
    )
    assert result.device.type == device
    assert result.dtype == torch.float64
    torch.testing.assert_close(result, bounds.new_tensor([[0.25]]), atol=1e-6, rtol=0)


def test_unsupported_acquisition():
    opt = NativeLBFGSOptimizer()
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    with pytest.raises(NotImplementedError):
        opt.optimize(Quadratic(), bounds, n_candidates=2)
    with pytest.raises(NotImplementedError):
        opt.optimize(Quadratic(), bounds, discrete_choices=bounds)
    with pytest.raises(ValueError):
        opt.optimize(Quadratic(), bounds.float())
    with pytest.raises(ValueError):
        NativeLBFGSOptimizer(max_time=5)


@pytest.mark.parametrize("outputs", [1, 2])
def test_native_gp(device, outputs):
    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device).unsqueeze(-1)
    y = torch.cat([torch.sin((i + 1) * x * 4) for i in range(outputs)], dim=-1)
    model = SingleTaskGP(x, y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    constructor = StandardModelConstructor(train_method="native_lbfgs")
    mll.train()
    with torch.no_grad():
        before = -mll(model(*model.train_inputs), model.train_targets).sum()
    constructor._train_model(model, mll)
    assert not model.training
    mll.train()
    with torch.no_grad():
        after = -mll(model(*model.train_inputs), model.train_targets).sum()
    assert torch.isfinite(after)
    assert after <= before + 1e-8
    model.eval()
    posterior = model.posterior(x)
    assert posterior.mean.dtype == torch.float64
    assert posterior.mean.device.type == device
    assert torch.isfinite(posterior.mean).all()


def test_native_configuration_roundtrip():
    generator = UpperConfidenceBoundGenerator(
        vocs=sinusoid_vocs,
        numerical_optimizer={"name": "native_LBFGS", "max_time": None},
        gp_constructor=StandardModelConstructor(
            train_method="native_lbfgs",
            train_config=LBFGSNumericalOptimizerConfig(maxiter=123),
        ),
    )
    restored = UpperConfidenceBoundGenerator.model_validate(generator.model_dump())
    assert isinstance(restored.numerical_optimizer, NativeLBFGSOptimizer)
    assert restored.gp_constructor.train_method == "native_lbfgs"
    assert restored.gp_constructor.train_config.maxiter == 123


@pytest.mark.parametrize(
    "case",
    ["partial", "all_failed", "nonfinite", "infeasible", "misaligned"],
)
def test_native_restart_acceptance(device, monkeypatch, case):
    from torch_numerics.adapters.botorch import NativeCandidateGenerator

    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64, device=device)
    starts = bounds.new_tensor([[[0.1]], [[0.9]]])

    def fake_generate(self, initial_conditions, acquisition_function, **kwargs):
        candidates = bounds.new_tensor([[[0.25]], [[0.5]]])
        scores = bounds.new_tensor([10.0, 1.0])
        success = [False, True]

        if case == "all_failed":
            success = [False, False]
        elif case == "nonfinite":
            success = [True, True]
            scores[0] = torch.nan
        elif case == "infeasible":
            success = [True, True]
            candidates[0, 0, 0] = 2.0
        elif case == "misaligned":
            success = [True]

        self.diagnostics.append(
            {
                "success": success,
                "status": [1 if flag else -1 for flag in success],
            }
        )
        return candidates, scores

    monkeypatch.setattr(NativeCandidateGenerator, "__call__", fake_generate)

    optimizer = NativeLBFGSOptimizer(n_restarts=2)

    if case in ("all_failed", "misaligned"):
        with pytest.raises(
            RuntimeError,
            match="No valid native acquisition restart|diagnostics do not match",
        ):
            optimizer.optimize(Quadratic(), bounds, batch_initial_conditions=starts)
    else:
        result = optimizer.optimize(
            Quadratic(), bounds, batch_initial_conditions=starts
        )
        assert result.dtype == torch.float64
        assert result.device.type == device
        torch.testing.assert_close(result, bounds.new_tensor([[0.5]]), atol=0, rtol=0)


@pytest.mark.parametrize("method", ["lbfgs", "adam", "native_lbfgs"])
@pytest.mark.parametrize("as_dict", [False, True])
def test_train_config_roundtrip(method, as_dict):
    from xopt.generators.bayesian.models.standard import AdamNumericalOptimizerConfig

    config = (
        AdamNumericalOptimizerConfig(lr=0.023)
        if method == "adam"
        else LBFGSNumericalOptimizerConfig(maxiter=123, gtol=2e-6)
    )
    constructor = StandardModelConstructor(
        train_method=method, train_config=config.model_dump() if as_dict else config
    )
    generator = UpperConfidenceBoundGenerator(
        vocs=sinusoid_vocs, gp_constructor=constructor
    )
    restored = UpperConfidenceBoundGenerator.model_validate_json(
        generator.model_dump_json()
    )
    assert restored.gp_constructor.train_config.model_dump() == config.model_dump()
