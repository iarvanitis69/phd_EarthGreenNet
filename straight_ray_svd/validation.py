"""Event-only splits, validation regularization, and frozen Eikonal tests."""
import numpy as np

OBSERVATIONS = ('P', 'peak_amplitude', 'peak_envelope')


def split_events(events, seed):
    if len(events) < 3:
        raise ValueError('Need at least three eligible events for disjoint splits')
    order = np.random.default_rng(seed).permutation(len(events))
    size = max(1, len(events)//5)
    return [[events[i] for i in indices] for indices in (order[2*size:], order[:size], order[size:2*size])]


def select_regularization(solver, train, matrix, validation, config):
    scores, best = [], np.full(train.shape[1], np.inf)
    parameters = [None] * len(best)
    for cutoff, damping in [(c, 0.) for c in config['cutoffs']] + [(0., d) for d in config['damping_km']]:
        estimate = solver.estimate(train, cutoff, damping, config['timing_sigma_s'])
        rmse = np.sqrt(np.mean((matrix @ estimate['model'] - validation)**2, axis=0))
        for i, error in enumerate(rmse):
            scores.append(dict(observation=OBSERVATIONS[i], cutoff=cutoff, damping_km=damping,
                               rmse_s=error, effective_rank=estimate['effective_rank']))
            if error < best[i]:
                best[i], parameters[i] = error, (cutoff, damping)
    return parameters, scores


def test_eikonal(events, grid, models):
    import torch
    from scipy.linalg import helmert
    from earthgreen.eikonal import solve, sample

    rows = []
    with torch.no_grad():
        for name, slowness in models.items():
            field_values = torch.as_tensor(slowness.reshape(grid.shape), dtype=torch.float64)
            for event in events:
                field = solve(field_values, event.source, grid.origin, grid.spacing)
                predictions = np.asarray([sample(field, p, grid.origin, grid.spacing).item()
                                          for p in event.stations])
                error = helmert(len(predictions)) @ (predictions - event.times[:, 0])
                rows.append(dict(model=name, event=event.name, equations=len(error),
                                 rmse_s=np.sqrt(np.mean(error**2))))
    return rows
