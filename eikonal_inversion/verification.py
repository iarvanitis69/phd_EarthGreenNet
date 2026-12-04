"""Numerical gates: homogeneous convergence, adjoints, and synthetic recovery."""
from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
import time

import numpy as np
from scipy.optimize import minimize

from .data import Event, Grid
from .objective import Objective, regularization
from .solver import Solver


def synthetic_grid(shape: tuple = (4, 4, 3)) -> Grid:
    spacing = np.array([1., 1.2, .8])/shape
    xyz = np.stack(np.meshgrid(*[(np.arange(n)+.5)*h for n, h in zip(shape, spacing)], indexing='ij'), -1)
    reference = np.full(shape, .2)
    return Grid(xyz, np.zeros(3), spacing, 1-xyz[..., 2], reference, .8*reference, 1.2*reference)


def synthetic_events(grid: Grid, seed: int = 182, count: int = 10) -> list[Event]:
    rng = np.random.default_rng(seed)
    extent = grid.spacing*grid.shape
    receivers = rng.uniform(.03, .97, (8, 3))*extent
    events = []
    for k in range(count):
        source = rng.uniform(.06, .94, 3)*extent
        i, j = np.triu_indices(len(receivers), 1)
        events.append(Event(f'synthetic_{k}', source, tuple(f'S{s}' for s in range(len(receivers))),
                            receivers, tuple('synthetic' for _ in receivers), np.zeros(len(receivers)),
                            i, j, np.zeros(len(i))))
    return events


def homogeneous_test(config: dict) -> dict:
    errors = []
    source = np.array([.13, .21, .17])
    receiver = np.array([.82, .77, .68])
    exact = float(.2*np.linalg.norm(receiver-source))
    zeros = []
    for shape in ((4, 5, 3), (8, 10, 6), (16, 20, 12)):
        grid = synthetic_grid(shape)
        solver = Solver(shape, grid.origin, grid.spacing, device=config['device'])
        tape = solver.solve(grid.reference, source)
        predicted = float(solver.sample(tape, receiver[None], source)[0])
        zeros.append(float(solver.sample(tape, source[None], source)[0]))
        errors.append(dict(shape=list(shape), exact_s=exact, predicted_s=predicted,
                           relative_error=abs(predicted-exact)/exact))
    passed = (all(z == 0 for z in zeros) and errors[-1]['relative_error'] < config['verification']['homogeneous_relative_tolerance']
              and all(y['relative_error'] < x['relative_error'] for x, y in zip(errors, errors[1:])))
    return dict(passed=bool(passed), convergence=errors, source_time_s=zeros,
                discretization='first-order Godunov FMM; off-grid source quadrature; trilinear receiver interpolation')


def check_gradient(objective: Objective, a: np.ndarray, config: dict, lambda1: float = .013,
                   lambda2: float = .021) -> dict:
    """Selected entries plus random directions at several steps, never full FD gradients."""
    evaluation = objective.evaluate(a, lambda1, lambda2)
    grad = evaluation.gradient.ravel()
    rng = np.random.default_rng(config['seed'])
    probes = []
    ids = list(np.argsort(np.abs(grad))[-3:]) + list(rng.choice(a.size, min(3, a.size), replace=False))
    for index in dict.fromkeys(ids):
        direction = np.zeros(a.size); direction[index] = 1.
        probes.append((f'voxel_{index}', direction.reshape(a.shape)))
    for index in range(3):
        direction = rng.normal(size=a.shape); direction /= np.linalg.norm(direction)
        probes.append((f'direction_{index}', direction))
    records = []
    for name, direction in probes:
        analytic = float(grad @ direction.ravel())
        attempts = []
        for epsilon in (1e-3, 1e-4, 1e-5):
            plus = objective.evaluate(a+epsilon*direction, lambda1, lambda2, False).metrics['total']
            minus = objective.evaluate(a-epsilon*direction, lambda1, lambda2, False).metrics['total']
            fd = (plus-minus)/(2*epsilon)
            absolute = abs(fd-analytic)
            relative = absolute/max(abs(fd), abs(analytic), 1e-12)
            passed = absolute <= config['verification']['gradient_absolute_tolerance'] + config['verification']['gradient_relative_tolerance']*max(abs(fd), abs(analytic))
            attempts.append(dict(epsilon=epsilon, finite_difference=fd, absolute_error=absolute,
                                 relative_error=relative, passed=bool(passed)))
        records.append(dict(probe=name, adjoint=analytic, attempts=attempts,
                            passed=any(item['passed'] for item in attempts)))
    return dict(passed=all(r['passed'] for r in records) and np.linalg.norm(grad) > 0,
                gradient_norm=float(np.linalg.norm(grad)), checks=records,
                stencil_note='Piecewise differentiable; stencil changes may spoil large-epsilon checks.')


def synthetic_gradient_test(config: dict) -> dict:
    grid = synthetic_grid((3, 4, 3))
    events = synthetic_events(grid, count=2)
    cfg = deepcopy(config); cfg['solver']['refinement'] = 1; cfg['solver']['workers'] = 1
    objective = Objective(grid, events, cfg)
    try:
        a = np.random.default_rng(42).normal(0, .3, grid.shape)
        return check_gradient(objective, a, cfg)
    finally:
        objective.close()


def synthetic_recovery(config: dict, noise_s: float) -> tuple[dict, dict]:
    """Generate arrivals on twice as many cells, invert a coarse anomaly field.

    Both computations use the same physical numerical vertex spacing, while the
    truth has a finer parameter grid and is not representable exactly by the
    coarse interpolation. This avoids an identical forward/inverse model.
    Noise is added to station times BEFORE forming correlated station pairs.
    """
    started = time.perf_counter()
    grid = synthetic_grid()
    fine = synthetic_grid(tuple(n*2 for n in grid.shape))
    extent = grid.spacing*grid.shape

    def anomaly(xyz):
        xyz = xyz/extent
        return (1.7*np.exp(-np.sum(((xyz-np.array([.40, .40, .44]))/.28)**2, axis=-1))
                - 1.1*np.exp(-np.sum(((xyz-np.array([.73, .68, .68]))/.23)**2, axis=-1)))

    true_a = anomaly(grid.centers)
    fine_s = regularization(anomaly(fine.centers), fine)[0]
    events = synthetic_events(grid)
    generator = Solver(fine.shape, fine.origin, fine.spacing, 1, config['device'])
    rng = np.random.default_rng(config['seed'])
    generated = []
    for event in events:
        tape = generator.solve(fine_s, event.source)
        times = generator.sample(tape, event.receivers, event.source)
        times += rng.normal(0, noise_s, len(times))
        generated.append(replace(event, observed=times[event.pair_i]-times[event.pair_j], arrival_relative=times))
    cfg = deepcopy(config); cfg['solver']['refinement'] = 2; cfg['solver']['workers'] = 1
    objective = Objective(grid, generated, cfg)
    history = []
    try:
        initial = objective.evaluate(np.zeros(grid.shape), gradient=False)
        def loss(flat):
            ev = objective.evaluate(flat.reshape(grid.shape), config['verification']['synthetic_lambda1'],
                                    config['verification']['synthetic_lambda2'])
            history.append(ev.metrics)
            return ev.metrics['total'], ev.gradient.ravel()
        result = minimize(loss, np.zeros(grid.reference.size), method='L-BFGS-B', jac=True,
                          options=dict(maxiter=config['verification']['synthetic_iterations'], ftol=1e-12, gtol=1e-9))
        recovered = result.x.reshape(grid.shape)
        final = objective.evaluate(recovered, gradient=False)
        true_s = regularization(true_a, grid)[0]
        final_s = regularization(recovered, grid)[0]
        initial_error = float(np.sqrt(np.mean((grid.reference-true_s)**2)))
        final_error = float(np.sqrt(np.mean((final_s-true_s)**2)))
        reduction = 1-final.metrics['arrival']/max(initial.metrics['arrival'], 1e-30)
        improvement = 1-final_error/initial_error
        report = dict(passed=bool(reduction >= config['verification']['minimum_synthetic_loss_reduction']
                                  and improvement > config['verification']['minimum_synthetic_model_improvement']),
                      noise_s=noise_s, initial_arrival=initial.metrics['arrival'], final_arrival=final.metrics['arrival'],
                      loss_reduction_fraction=reduction, initial_model_rmse_s_km=initial_error,
                      final_model_rmse_s_km=final_error, model_improvement_fraction=improvement,
                      model_correlation=float(np.corrcoef((true_s-grid.reference).ravel(), (final_s-grid.reference).ravel())[0, 1]),
                      generation_shape=list(fine.shape), inversion_shape=list(grid.shape),
                      inverse_crime=False, iterations=int(result.nit), termination=str(result.message),
                      elapsed_s=time.perf_counter()-started)
        arrays = dict(true_a=true_a, recovered_a=recovered, true_slowness=true_s,
                      recovered_slowness=final_s, initial_slowness=grid.reference,
                      history=history, residuals_before=np.concatenate(initial.residuals),
                      residuals_after=np.concatenate(final.residuals))
        return report, arrays
    finally:
        objective.close()


def reciprocity_test(grid: Grid, events: list[Event], config: dict) -> dict:
    """Verify discrete reciprocity on selected real geometry and heterogeneous fields.

    A failed audit automatically keeps event-source solves; requesting stations
    explicitly never bypasses this gate. A strict tolerance avoids silently
    replacing the chosen discrete forward operator by a different one.
    """
    solver = Solver(grid.shape, grid.origin, grid.spacing, config['solver']['refinement'], config['device'])
    chosen = events[::max(1, len(events)//6)][:6]
    checks = []
    rng = np.random.default_rng(config['seed'])
    for label, a in [('reference', np.zeros(grid.shape)), ('heterogeneous', rng.normal(0, .2, grid.shape))]:
        s = regularization(a, grid)[0]
        for event in chosen:
            forward_tape = solver.solve(s, event.source)
            for receiver in event.receivers[:2]:
                forward = float(solver.sample(forward_tape, receiver[None], event.source)[0])
                reverse_tape = solver.solve(s, receiver)
                reverse = float(solver.sample(reverse_tape, event.source[None], receiver)[0])
                absolute = abs(forward-reverse)
                tolerance = config['solver']['reciprocity_absolute_tolerance_s'] + config['solver']['reciprocity_relative_tolerance']*max(forward, reverse)
                checks.append(dict(field=label, event=event.id, forward_s=forward, reverse_s=reverse,
                                   absolute_error_s=absolute, passed=bool(absolute <= tolerance)))
    return dict(passed=all(row['passed'] for row in checks), checks=checks,
                interpretation='Continuous reciprocity need not hold exactly for the off-grid discrete source/interpolation. Failure selects event solves.')
