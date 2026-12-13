"""Opt-in FP64 GP fitting using the Phase 6 native box solver."""

from copy import deepcopy

import torch
from botorch.optim.closures import get_loss_closure_with_grads
from botorch.optim.utils import get_parameters_and_bounds


def fit_native_gp(mll, *, maxiter=500, gtol=1e-5, ftol=2.2e-9):
    """Fit the joint negative MLL, retaining shared parameters and raw bounds."""
    from torch_numerics import minimize_lbfgsb

    params, bounds = get_parameters_and_bounds(mll, requires_grad=True)
    if not params:
        return mll.eval()
    tensors = list(params.values())
    device = tensors[0].device
    if any(p.dtype != torch.float64 or p.device != device for p in tensors):
        raise ValueError("Native GP fitting requires FP64 on one device")
    if any(
        p.is_floating_point() and (p.dtype != torch.float64 or p.device != device)
        for p in list(mll.parameters()) + list(mll.buffers())
    ):
        raise ValueError("Native GP model requires FP64 on one device")
    sizes = [p.numel() for p in tensors]
    x0 = torch.cat([p.detach().reshape(-1) for p in tensors])
    lower, upper = [], []
    for name, p in params.items():
        lo, hi = bounds.get(name, (None, None))
        lower.append(
            torch.as_tensor(
                -torch.inf if lo is None else lo, dtype=p.dtype, device=device
            )
            .expand_as(p)
            .reshape(-1)
        )
        upper.append(
            torch.as_tensor(
                torch.inf if hi is None else hi, dtype=p.dtype, device=device
            )
            .expand_as(p)
            .reshape(-1)
        )

    def assign(z):
        with torch.no_grad():
            for p, part in zip(tensors, z.split(sizes)):
                p.copy_(part.reshape_as(p))

    snapshot = deepcopy(mll.state_dict())
    modes = [(module, module.training) for module in mll.modules()]
    try:
        mll.train()
        closure = get_loss_closure_with_grads(mll, parameters=params)

        def objective(z):
            assign(z)
            loss, grads = closure()
            loss = loss.sum()
            if loss.dtype != torch.float64 or loss.device != device:
                raise ValueError("Native GP loss must be FP64 on the solver device")
            if len(grads) != len(tensors):
                raise RuntimeError("Unexpected GP gradient count")
            if any(
                g is not None and (g.dtype != torch.float64 or g.device != device)
                for g in grads
            ):
                raise ValueError(
                    "Native GP gradients must be FP64 on the solver device"
                )
            gradient = torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                    for p, g in zip(tensors, grads)
                ]
            )
            # The BoTorch closure differentiates module parameters, not z.
            # Supply its exact first derivative to the vector solver.
            return loss.detach() + ((z - z.detach()) * gradient).sum()

        result = minimize_lbfgsb(
            objective,
            x0,
            torch.cat(lower),
            torch.cat(upper),
            maxiter=maxiter,
            gtol=gtol,
            ftol=ftol,
        )
        if not result.success:
            raise RuntimeError(f"Native GP fitting failed: {result.message}")
        assign(result.x)
        mll.zero_grad(set_to_none=True)
        return mll.eval()
    except Exception:
        mll.load_state_dict(snapshot)
        mll.zero_grad(set_to_none=True)
        for module, mode in modes:
            module.training = mode
        raise
