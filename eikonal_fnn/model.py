"""Coordinate FNN and a custom backward using the existing discrete adjoint."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.autograd.function import once_differentiable

from eikonal_inversion.data import Grid
from eikonal_inversion.objective import Objective, Evaluation, regularization


class CoordinateFNN(nn.Module):
    """Weights/biases alone parameterize the complete shared voxel field a."""
    def __init__(self, grid: Grid, hidden_layers: list[int], activation: str, seed: int):
        super().__init__()
        self.shape = grid.shape
        normalized = 2*(grid.centers-grid.origin)/(grid.spacing*np.asarray(grid.shape))-1
        self.register_buffer('coordinates', torch.as_tensor(normalized.reshape(-1, 3), dtype=torch.float64))
        activations = dict(tanh=nn.Tanh, relu=nn.ReLU, silu=nn.SiLU)
        if activation not in activations:
            raise ValueError('Unsupported FNN activation.')
        layers = []
        # Initialize on CPU with a local RNG scope, identically on CPU and CUDA.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            widths = [3]+list(hidden_layers)+[1]
            for index, (incoming, outgoing) in enumerate(zip(widths, widths[1:])):
                linear = nn.Linear(incoming, outgoing, dtype=torch.float64)
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
                layers.append(linear)
                if index < len(widths)-2:
                    layers.append(activations[activation]())
            # a=0 exactly; symmetric sigmoid bounds then give S=S_ref exactly.
            # Hidden weights receive gradients after the output layer first moves.
            nn.init.zeros_(layers[-1].weight)
        self.layers = nn.Sequential(*layers)

    def forward(self) -> torch.Tensor:
        return self.layers(self.coordinates).reshape(self.shape)


@dataclass
class LossContext:
    objective: Objective
    last: Evaluation | None = None


class AdjointLoss(torch.autograd.Function):
    """Return the three existing losses and propagate their exact discrete gradients.

    FMM/adjoint may run on CPU or CUDA. NumPy voxel derivatives are transferred
    back onto the FNN device. No independent a/S Parameter or optimizer exists.
    This first-derivative bridge intentionally does not support double backward.
    """
    @staticmethod
    def forward(ctx, a: torch.Tensor, context: LossContext) -> torch.Tensor:
        field = a.detach().cpu().numpy()
        evaluation = context.objective.evaluate(field, gradient=True)
        context.last = evaluation
        _, _, spatial, prior, grad_spatial, grad_prior = regularization(
            field, context.objective.grid, context.objective.config['distance_weighted_spatial'])
        derivatives = np.stack((evaluation.arrival_gradient, grad_spatial, grad_prior))
        ctx.save_for_backward(torch.as_tensor(derivatives, dtype=a.dtype, device=a.device))
        return a.new_tensor([evaluation.metrics['arrival'], spatial, prior])

    @staticmethod
    @once_differentiable
    def backward(ctx, coefficients):
        derivatives, = ctx.saved_tensors
        return (derivatives*coefficients.reshape(3, 1, 1, 1)).sum(0), None


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def verify_network_gradients(model: CoordinateFNN, objective: Objective,
                             relative_tolerance: float = 1e-4, absolute_tolerance: float = 1e-8) -> dict:
    """Finite-difference selected entries in every weight/bias block and directions.

    Verification perturbs a COPY of the zero-output initial model so gradients
    reach every hidden layer. The actual training initialization is untouched.
    """
    net = deepcopy(model)
    output = net.layers[-1]
    with torch.no_grad():
        values = torch.linspace(-.025, .035, output.weight.numel(), device=output.weight.device, dtype=torch.float64)
        output.weight.copy_(values.reshape_as(output.weight))
        output.bias.fill_(.037)
    context = LossContext(objective)
    parameters = list(net.parameters())
    weights = next(net.parameters()).new_tensor([1., .013, .021])
    losses = AdjointLoss.apply(net(), context)
    (losses*weights).sum().backward()
    flat = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    gradient = torch.cat([p.grad.flatten() for p in parameters])
    probes = []
    offset = 0
    for name, parameter in net.named_parameters():
        direction = torch.zeros_like(flat)
        index = int(parameter.grad.abs().flatten().argmax())
        direction[offset+index] = 1
        probes.append((name, direction))
        offset += parameter.numel()
    rng = np.random.default_rng(42)
    for index in range(2):
        direction = torch.as_tensor(rng.normal(size=flat.numel()), dtype=flat.dtype, device=flat.device)
        direction /= direction.norm()
        probes.append((f'direction_{index}', direction))
    records = []
    try:
        for name, direction in probes:
            analytic = float(gradient @ direction)
            attempts = []
            for epsilon in (1e-3, 1e-4, 1e-5):
                values = []
                for sign in (1, -1):
                    torch.nn.utils.vector_to_parameters(flat+sign*epsilon*direction, parameters)
                    with torch.no_grad():
                        field = net().cpu().numpy()
                    values.append(objective.evaluate(field, .013, .021, False).metrics['total'])
                fd = (values[0]-values[1])/(2*epsilon)
                error = abs(fd-analytic)
                attempts.append(dict(epsilon=epsilon, finite_difference=fd, absolute_error=error,
                                     relative_error=error/max(abs(fd), abs(analytic), 1e-12),
                                     passed=bool(error <= absolute_tolerance+relative_tolerance*max(abs(fd), abs(analytic)))))
            records.append(dict(parameter=name, adjoint=analytic, attempts=attempts,
                                passed=any(row['passed'] for row in attempts)))
    finally:
        torch.nn.utils.vector_to_parameters(flat, parameters)
    return dict(passed=bool(torch.isfinite(gradient).all()) and float(gradient.norm()) > 0 and all(r['passed'] for r in records),
                parameter_gradient_norm=float(gradient.norm()), checks=records,
                initialization_unchanged=True, trainable_parameters=parameter_count(model))
