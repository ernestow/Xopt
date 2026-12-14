"""Fault injection for the remaining Phase 7 native fitting guards."""

import pytest
import torch
from botorch.models import SingleTaskGP
from gpytorch import ExactMarginalLogLikelihood

from xopt.generators.bayesian.models import native


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fault", ["loss_dtype", "gradient_dtype", "gradient_count"])
def test_remaining_native_guards(device, fault, monkeypatch):
    library = pytest.importorskip("torch_numerics")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.linspace(0, 1, 12, dtype=torch.float64, device=device)[:, None]
    y = torch.sin(4 * x)
    if fault != "gradient_count":
        y = torch.cat([y, torch.cos(3 * x)], dim=-1)
    model = SingleTaskGP(x, y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model).train()
    before = {name: value.clone() for name, value in mll.state_dict().items()}
    calls = []

    def invoke(objective, x0, *args, **kwargs):
        calls.append(True)
        objective(x0.detach().clone().requires_grad_(True))
        pytest.fail("Invalid objective was accepted")

    if fault == "gradient_count":
        monkeypatch.setattr(library, "minimize_lbfgsb", invoke)
        with pytest.raises(RuntimeError, match="gradient count"):
            native.fit_native_gp(mll, closure=lambda: (x.sum(), []))
    else:
        monkeypatch.setattr(library, "minimize_batched", invoke)
        if fault == "loss_dtype":
            monkeypatch.setattr(
                native, "get_loss_closure", lambda _: lambda: x.new_ones(2).float()
            )
        else:
            original = torch.autograd.grad

            def wrong_gradient(*args, **kwargs):
                return tuple(
                    g.float() if g is not None else None
                    for g in original(*args, **kwargs)
                )

            monkeypatch.setattr(torch.autograd, "grad", wrong_gradient)
        with pytest.raises(ValueError, match="FP64"):
            native.fit_native_gp(mll)
    assert calls, "Expected solver route was not exercised"
    for name, value in mll.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
