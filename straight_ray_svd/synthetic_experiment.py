"""Straight-ray algebra checks and independent 2D acoustic wave simulations."""
from dataclasses import replace

import numpy as np
from scipy.signal import hilbert

from earthgreen.eikonal_data import Geometry

from .build_sparse_matrix import Event, assemble
from .peak_extraction import extrema
from .svd_inversion import Inversion
from .validation import select_regularization, split_events


def mathematical(seed, budget):
    random = np.random.default_rng(seed)
    grid = Geometry((5, 5, 3), np.zeros(3), np.ones(3), {}, {})
    shape = np.array(grid.shape)
    events = [Event(str(i), random.uniform(0, shape), list(range(5)),
                    random.uniform(0, shape, (5, 3)), np.zeros((5, 3))) for i in range(8)]
    rays, matrix, _ = assemble(events, grid)
    reference = np.full(matrix.shape[1], .2)
    truth = reference + random.uniform(-.02, .02, len(reference))
    times = (rays @ truth).reshape(len(events), 5, 1)
    events = [replace(event, times=np.broadcast_to(time + 7*i, (5, 3)))
              for i, (event, time) in enumerate(zip(events, times))]
    _, _, b = assemble(events, grid)
    solver = Inversion(matrix, reference, budget)
    fit = solver.estimate(b, 0, 0, .02)
    recovered = fit['model'][:, 0]
    vectors = solver.vt[solver.numerical]
    projected = reference.copy()
    projected[solver.active] += vectors.T @ (vectors @ (truth-reference)[solver.active])
    np.testing.assert_allclose(recovered, projected, atol=1e-12)
    np.testing.assert_allclose(matrix @ recovered, b[:, 0], atol=1e-12)
    return dict(truth=truth, model=recovered, projected_truth=projected,
                singular_values=solver.s, rank=fit['effective_rank'], nullity=fit['nullity'],
                equations=matrix.shape[0], unknowns=matrix.shape[1],
                resolution=fit['resolution_diagonal'], null_space=fit['null_space_diagonal'],
                rmse_s_per_km=np.sqrt(np.mean((truth-recovered)**2)))


def acoustic_traces(speed, source, receivers, dx, dt, samples):
    """Solve p_tt = c² Laplacian(p) + source, with an edge sponge."""
    previous = np.zeros_like(speed)
    current = previous.copy()
    along = np.minimum(np.arange(len(speed)), np.arange(len(speed))[::-1])
    edge = np.minimum(along[:, None], along[None, :])
    sponge = np.exp(-.09 * np.maximum(0, 1-edge/12)**2)
    courant = (speed[1:-1, 1:-1]*dt/dx)**2
    if courant.max() >= .5:
        raise ValueError('2D acoustic CFL condition violated')
    traces = np.zeros((samples, len(receivers)))
    source = np.asarray(source, dtype=float)
    i, j = np.floor(source).astype(int)
    x, y = source-(i, j)
    # Distribute a point source at a fractional cell location on the same grid.
    weights = np.outer([1-x, x], [1-y, y])
    for step in range(samples):
        future = np.zeros_like(current)
        center = current[1:-1, 1:-1]
        laplacian = (current[2:, 1:-1]+current[:-2, 1:-1]+current[1:-1, 2:]
                     +current[1:-1, :-2]-4*center)
        future[1:-1, 1:-1] = 2*center-previous[1:-1, 1:-1]+courant*laplacian
        # Compact causal pulse with zero integral.
        if step < 32:
            phase = np.pi * step/32
            future[i:i+2, j:j+2] += weights*np.sin(2*phase)*np.sin(phase)**2
        previous, current = current*sponge, future*sponge
        traces[step] = current[tuple(receivers.T)]
    return traces


def physical(config):
    random = np.random.default_rng(config['seed'])
    n, dx, dt = 101, .1, .008
    grid = Geometry((10, 10, 1), np.array([-.05, -.05, 0]), np.ones(3), {}, {})
    sources = random.integers(23, 78, (12, 2))
    stations = np.array([[20, 20], [20, 50], [20, 80], [80, 20], [80, 50], [80, 80]])
    x, y = np.indices((n, n))
    reference = np.full(100, 1/4.5)
    models = {
        'homogeneous': np.full((n, n), 4.5),
        'layered': np.where(y < 50, 4., 5.),
        'gaussian': 1/(1/4.5*(1+.18*np.exp(-((x-55)**2+(y-55)**2)/(2*13**2)))),
    }
    for name, speed in models.items():
        events, waveforms = [], []
        for i, source in enumerate(sources):
            traces = acoustic_traces(speed, source, stations, dx, dt, 330)
            waveforms.append(traces)
            envelope = abs(hilbert(traces, axis=0))
            picks = []
            for trace, env in zip(traces.T, envelope.T):
                # Estimate onset via a trace-relative threshold. Acoustic waves carry P only.
                candidates = np.flatnonzero(abs(trace) >= .02*np.max(abs(trace)))
                if not len(candidates) or np.max(abs(trace)) == 0:
                    raise ValueError('synthetic_receiver_has_no_signal')
                p = candidates[0]
                a, h, _, _ = extrema(trace, env, p, min(len(trace), p+100))
                picks.append(np.asarray([p, a, h])*dt)
            events.append(Event(str(i), np.r_[source*dx, .5], list(range(len(stations))),
                                np.c_[stations*dx, np.full(len(stations), .5)], np.asarray(picks)))
        train, validation, test = split_events(events, config['seed'])
        _, a, b = assemble(train, grid)
        _, av, bv = assemble(validation, grid)
        _, at, bt = assemble(test, grid)
        solver = Inversion(a, reference, config['max_dense_mib'])
        parameters, _ = select_regularization(solver, b, av, bv, config)
        fits = [solver.estimate(b[:, i:i+1], *parameter, 0) for i, parameter in enumerate(parameters)]
        recovered = np.column_stack([fit['model'][:, 0] for fit in fits])
        truth = (1/speed[:100, :100]).reshape(10, 10, 10, 10).mean(axis=(1, 3)).ravel()
        yield name, dict(truth=truth, reference=reference, model=recovered, waveforms=waveforms,
                         picks_s=[event.times for event in events], dt_s=dt, speed_km_s=speed,
                         source_indices=sources, station_indices=stations,
                         rmse_s_per_km=np.sqrt(np.mean((recovered-truth[:, None])**2, axis=0)),
                         reference_rmse_s_per_km=np.sqrt(np.mean((reference-truth)**2)),
                         test_rmse_s=np.sqrt(np.mean((at @ recovered-bt)**2, axis=0)),
                         singular_values=solver.s, regularization=parameters,
                         effective_rank=[fit['effective_rank'] for fit in fits],
                         equations=a.shape[0], unknowns=a.shape[1])
