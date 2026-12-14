"""Constructor-level FP64 qualification and dependency upgrade contracts."""

from importlib.metadata import version
from copy import deepcopy

import pandas as pd
import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.optim.closures import get_loss_closure
from gpytorch import ExactMarginalLogLikelihood
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood
from gpytorch.likelihoods.noise_models import HomoskedasticNoise

from xopt.generators.bayesian.models.standard import (
    BatchedModelConstructor,
    StandardModelConstructor,
)
from xopt.numerical_optimizer import NativeLBFGSOptimizer


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    pytest.importorskip("torch_numerics")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_dependency_contract(device):
    assert version("botorch") == "0.18.1", "Requalify native routing before upgrade"
    assert version("gpytorch") == "1.15.2", "Requalify native routing before upgrade"
    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device)[:, None]
    model = SingleTaskGP(x, torch.cat([x.sin(), x.cos()], dim=-1))
    assert model._aug_batch_shape == torch.Size([2])
    assert type(model.likelihood.noise_covar) is HomoskedasticNoise
    mll = ExactMarginalLogLikelihood(model.likelihood, model).train()
    assert get_loss_closure(mll)().shape == (2,)


def data_fixture():
    x = torch.linspace(0, 1, 16, dtype=torch.float64)
    return pd.DataFrame(
        {"x": x.numpy(), "f": (4 * x).sin().numpy(), "g": (3 * x).cos().numpy()}
    )


def objective(model):
    model.train()
    mll = ExactMarginalLogLikelihood(model.likelihood, model).train()
    with torch.no_grad():
        value = get_loss_closure(mll)().detach()
    assert value.dtype == torch.float64
    assert torch.isfinite(value).all()
    return value


@pytest.mark.parametrize(
    "variant",
    ["batch", "shared", "fixed_noise", "heteroskedastic", "kernel", "mean", "cached"],
)
def test_constructor_reference(device, variant, monkeypatch):
    import torch_numerics

    data = data_fixture()
    cls = StandardModelConstructor
    outcomes = ["f"]
    kwargs = {}
    if variant in ("batch", "shared", "fixed_noise"):
        cls = BatchedModelConstructor
        outcomes = ["f", "g"]
    if variant in ("shared", "kernel"):
        kwargs["covar_modules"] = {"f": ScaleKernel(RBFKernel()).double()}
    if variant == "mean":
        from gpytorch.means import LinearMean

        mean = LinearMean(1).double()
        with torch.no_grad():
            mean.weights.fill_(0.1)
            mean.bias.zero_()
        kwargs["mean_modules"] = {"f": mean}
    if variant in ("fixed_noise", "heteroskedastic"):
        for name in outcomes:
            data[name + "_var"] = 0.02 + 0.01 * data.x
    config = {"maxiter": 1000, "gtol": 1e-7, "ftol": 1e-12}
    native = cls(train_method="native_lbfgs", train_config=config, **deepcopy(kwargs))
    scipy = cls(train_method="lbfgs", train_config=config, **deepcopy(kwargs))
    calls = []
    for name in ("minimize_batched", "minimize_lbfgsb"):
        original = getattr(torch_numerics, name)

        def record(*args, _original=original, _name=name, **kw):
            calls.append(_name)
            return _original(*args, **kw)

        monkeypatch.setattr(torch_numerics, name, record)
    args = (["x"], outcomes, data)
    build = {"input_bounds": {"x": [0, 1]}, "device": device}
    torch.manual_seed(123)
    expected = scipy.build_model(*args, **build)
    torch.manual_seed(123)
    actual = native.build_model(*args, **build)
    if variant == "cached":
        native.use_cached_hyperparameters = True
        scipy.use_cached_hyperparameters = True
        actual = native.build_model(*args, **build)
        expected = scipy.build_model(*args, **build)
    assert calls
    if variant == "batch":
        assert "minimize_batched" in calls
    if variant == "shared":
        assert "minimize_batched" not in calls
    if variant == "fixed_noise":
        assert isinstance(actual.likelihood, FixedNoiseGaussianLikelihood)
    for a, b in zip(
        getattr(actual, "models", [actual]), getattr(expected, "models", [expected])
    ):
        assert not a.training and not b.training, (
            "Fit must complete, not return untrained model"
        )
        assert all(
            p.dtype == torch.float64 and p.device.type == device for p in a.parameters()
        )
        actual_loss, reference_loss = objective(a), objective(b)
        if variant == "mean":
            assert actual_loss.numel() == 1, actual_loss.shape
            assert reference_loss.numel() == 1, reference_loss.shape
            print("Native NLL:", actual_loss.item())
            print("SciPy NLL:", reference_loss.item())
        if variant == "shared":
            assert actual_loss.sum() <= reference_loss.sum() + 1e-6
        else:
            assert torch.all(actual_loss <= reference_loss + 1e-6)
        a.eval()
        x = torch.tensor([[0.25], [0.75]], dtype=torch.float64, device=device)
        with torch.no_grad():
            posterior = a.posterior(x)
        assert posterior.mean.dtype == torch.float64
        assert posterior.mean.device.type == device
        assert torch.isfinite(posterior.mean).all()
        assert torch.isfinite(posterior.variance).all()


def test_acquisition_module_device(device):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    other = "cuda" if device == "cpu" else "cpu"
    function = torch.nn.Linear(1, 1).to(device=other, dtype=torch.float64)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.float64, device=device)
    with pytest.raises(ValueError, match="module must match bounds device"):
        NativeLBFGSOptimizer().optimize(function, bounds)
