"""CPU/CUDA agreement through the complete coordinate-network adjoint chain."""
from copy import deepcopy
import numpy as np
import torch

from eikonal_inversion.objective import Objective
from eikonal_inversion.verification import synthetic_grid, synthetic_events
from .model import CoordinateFNN, AdjointLoss, LossContext


def cpu_gpu_check(physical: dict) -> dict:
    grid = synthetic_grid((3, 4, 3))
    events = synthetic_events(grid, count=2)
    results = []
    for device in ('cpu', 'gpu'):
        cfg = deepcopy(physical); cfg['device'] = device; cfg['solver']['workers'] = 1
        objective = Objective(grid, events, cfg)
        model = CoordinateFNN(grid, [5, 5], 'tanh', 42).to('cuda' if device == 'gpu' else 'cpu')
        with torch.no_grad():
            model.layers[-1].weight.fill_(.02); model.layers[-1].bias.fill_(.01)
        try:
            losses = AdjointLoss.apply(model(), LossContext(objective))
            (losses*losses.new_tensor([1., .013, .021])).sum().backward()
            results.append((losses.detach().cpu().numpy(), torch.cat([p.grad.flatten() for p in model.parameters()]).cpu().numpy()))
        finally: objective.close()
    error = float(np.max(np.abs(results[0][1]-results[1][1])))
    return dict(passed=bool(np.allclose(results[0][0], results[1][0], atol=1e-10, rtol=1e-8)
                            and np.allclose(results[0][1], results[1][1], atol=1e-10, rtol=1e-7)),
                max_loss_error=float(np.max(np.abs(results[0][0]-results[1][0]))),
                max_parameter_gradient_error=error)
