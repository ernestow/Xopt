"""Opt-in FP64 GP fitting using the Phase 6 native box solver."""

from copy import deepcopy
from functools import partial
import logging
from time import monotonic
import warnings
from math import isfinite

from botorch.exceptions import OptimizationWarning
from botorch.optim.core import OptimizationResult, OptimizationStatus

import torch
from gpytorch.likelihoods.noise_models import HomoskedasticNoise
from botorch.optim.closures import get_loss_closure, get_loss_closure_with_grads
from botorch.optim.utils import get_parameters_and_bounds
from linear_operator.utils.errors import NanError, NotPSDError


logger = logging.getLogger(__name__)


def fit_native_gp(
    mll,
    parameters=None,
    bounds=None,
    closure=None,
    closure_kwargs=None,
    options=None,
    callback=None,
    timeout_sec=None,
):
    """BoTorch optimizer hook for the joint FP64 negative MLL."""
    if timeout_sec is not None or callback is not None:
        raise NotImplementedError(
            "Native GP fitting does not support timeout or callback"
        )
    try:
        from torch_numerics import minimize_batched, minimize_lbfgsb
    except ModuleNotFoundError as exc:
        if exc.name != "torch_numerics":
            raise
        raise ImportError(
            "native_lbfgs requires torch_numerics; see docs/native-numerics/README.md"
        ) from exc
    started = monotonic()
    options = dict(options or {})
    if set(options) - {"maxiter", "gtol", "ftol"}:
        raise NotImplementedError("Unsupported native GP optimizer options")
    defaults, raw_bounds = get_parameters_and_bounds(mll, requires_grad=True)
    params = defaults if parameters is None else parameters
    bounds = {**raw_bounds, **(bounds or {})}
    if not params:
        raise ValueError("Native GP fitting requires trainable parameters")
    tensors = list(params.values())
    device = tensors[0].device
    if any(p.dtype != torch.float64 or p.device != device for p in tensors):
        raise ValueError("Native GP fitting requires FP64 on one device")
    if any(
        p.is_floating_point() and (p.dtype != torch.float64 or p.device != device)
        for p in list(mll.parameters()) + list(mll.buffers())
    ):
        raise ValueError("Native GP model requires FP64 on one device")
    batch_shape = getattr(mll.model, "_aug_batch_shape", torch.Size())
    # A matching leading dimension alone does not establish independence.
    # Check the declared batch shape of each owning module when available.
    owners = {
        id(p): module
        for module in mll.modules()
        for p in module.parameters(recurse=False)
    }
    independent = (
        closure is None
        and closure_kwargs is None
        and batch_shape.numel() > 1
        and all(p.shape[: len(batch_shape)] == batch_shape for p in tensors)
        and all(
            (
                getattr(owners.get(id(p)), "batch_shape", None) == batch_shape
                or type(owners.get(id(p))) is HomoskedasticNoise
            )
            for p in tensors
        )
    )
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

    def valid_result(x, fun, grad, lo, hi):
        return (
            x.shape == lo.shape
            and grad.shape == x.shape
            and x.dtype == grad.dtype == torch.float64
            and x.device == grad.device == device
            and bool(torch.isfinite(x).all())
            and bool(torch.isfinite(grad).all())
            and bool(
                torch.isfinite(
                    torch.as_tensor(fun, dtype=torch.float64, device=device)
                ).all()
            )
            and bool(((x >= lo) & (x <= hi)).all())
        )

    snapshot = deepcopy(mll.state_dict())
    modes = [(module, module.training) for module in mll.modules()]
    finite_start = False
    rejected_trials = 0

    def reject_trial(z, exc, *, batched=False):
        nonlocal rejected_trials
        # A numeric exception at the initial point is not a rejected trial.
        # Preserve its original type and traceback for BoTorch / the caller.
        if not finite_start:
            raise exc
        rejected_trials += 1
        if rejected_trials == 1:
            logger.warning(
                "Native GP rejected an invalid %s trial on %s: %s: %s",
                "batched" if batched else "joint",
                device,
                type(exc).__name__,
                exc,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Rejected raw GP parameter ranges: %s",
                    {
                        name: (float(p.detach().amin()), float(p.detach().amax()))
                        for name, p in params.items()
                    },
                )
        mll.zero_grad(set_to_none=True)
        # The solvers already reject +inf objectives. Use a differentiable
        # value with a zero derivative; never multiply inf or NaN by zero.
        zero = torch.where(torch.isfinite(z), z, 0.0) * 0.0
        return (zero.sum(dim=1) if batched else zero.sum()) + float("inf")

    def note_valid(loss, gradient):
        nonlocal finite_start
        if not finite_start:
            finite_start = bool(
                torch.isfinite(loss).all() & torch.isfinite(gradient).all()
            )

    def record_rejections(message):
        if rejected_trials:
            message += f"; rejected {rejected_trials} invalid GP trial evaluation(s)"
            logger.info(message)
        return message

    try:
        if independent:
            batch_size = batch_shape.numel()
            widths = [size // batch_size for size in sizes]

            def pack(parts):
                return torch.cat([p.reshape(batch_size, -1) for p in parts], dim=1)

            def assign_rows(z):
                with torch.no_grad():
                    for p, part in zip(tensors, z.split(widths, dim=1)):
                        p.copy_(part.reshape_as(p))

            forward = get_loss_closure(mll)

            def row_objective(z):
                assign_rows(z)
                try:
                    loss = forward().reshape(batch_size)
                except (NanError, NotPSDError) as exc:
                    # The batched closure does not identify the bad row.
                    # Reject this entire trial evaluation; the solver backs
                    # off pending rows without inventing per-row scores.
                    return reject_trial(z, exc, batched=True)
                if loss.dtype != torch.float64 or loss.device != device:
                    raise ValueError("Native GP loss must be FP64 on the solver device")
                try:
                    grads = torch.autograd.grad(loss.sum(), tensors, allow_unused=True)
                except (NanError, NotPSDError) as exc:
                    return reject_trial(z, exc, batched=True)
                if any(
                    g is not None and (g.dtype != torch.float64 or g.device != device)
                    for g in grads
                ):
                    raise ValueError(
                        "Native GP gradients must be FP64 on the solver device"
                    )
                gradient = pack(
                    [
                        torch.zeros_like(p) if g is None else g.detach()
                        for p, g in zip(tensors, grads)
                    ]
                )
                note_valid(loss, gradient)
                return loss.detach() + ((z - z.detach()) * gradient).sum(dim=1)

            result = minimize_batched(
                row_objective,
                pack([p.detach() for p in tensors]),
                pack(lower),
                pack(upper),
                **options,
            )
            codes = result.status.tolist()
            failed = any(code < 0 for code in codes)
            status = (
                OptimizationStatus.FAILURE
                if any(code not in (1, 2, -2) for code in codes)
                else OptimizationStatus.STOPPED
                if failed
                else OptimizationStatus.SUCCESS
            )
            message = record_rejections(f"Native GP batch statuses: {codes}")
            if (
                not isinstance(result.fun, torch.Tensor)
                or result.fun.shape != (batch_size,)
                or result.fun.dtype != torch.float64
                or result.fun.device != device
                or not valid_result(
                    result.x, result.fun, result.grad, pack(lower), pack(upper)
                )
            ):
                status = OptimizationStatus.FAILURE
                message += "; invalid numerical result"
            if status == OptimizationStatus.FAILURE:
                mll.load_state_dict(snapshot)
                warnings.warn(message, OptimizationWarning)
            else:
                assign_rows(result.x)
            mll.zero_grad(set_to_none=True)
            return OptimizationResult(
                step=int(result.nit.max()),
                fval=float(result.fun.sum())
                if status != OptimizationStatus.FAILURE
                else float("inf"),
                status=status,
                runtime=monotonic() - started,
                message=message,
            )

        if closure is None:
            closure = get_loss_closure_with_grads(mll, parameters=params)
        if closure_kwargs is not None:
            closure = partial(closure, **closure_kwargs)

        def objective(z):
            assign(z)
            try:
                loss, grads = closure()
            except (NanError, NotPSDError) as exc:
                return reject_trial(z, exc)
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
            note_valid(loss, gradient)
            return loss.detach() + ((z - z.detach()) * gradient).sum()

        result = minimize_lbfgsb(
            objective,
            x0,
            torch.cat(lower),
            torch.cat(upper),
            **options,
        )
        status = (
            OptimizationStatus.SUCCESS
            if result.success
            else OptimizationStatus.STOPPED
            if result.message == "ITERATION_LIMIT"
            else OptimizationStatus.FAILURE
        )
        message = record_rejections(result.message)
        if not isfinite(result.fun) or not valid_result(
            result.x, result.fun, result.grad, torch.cat(lower), torch.cat(upper)
        ):
            status = OptimizationStatus.FAILURE
            message += "; invalid numerical result"
        if status == OptimizationStatus.FAILURE:
            mll.load_state_dict(snapshot)
            warnings.warn(f"Native GP optimizer failed: {message}", OptimizationWarning)
        else:
            assign(result.x)
        mll.zero_grad(set_to_none=True)
        return OptimizationResult(
            step=result.nit,
            fval=result.fun,
            status=status,
            runtime=monotonic() - started,
            message=message,
        )
    except Exception:
        mll.load_state_dict(snapshot)
        mll.zero_grad(set_to_none=True)
        for module, mode in modes:
            module.training = mode
        raise
