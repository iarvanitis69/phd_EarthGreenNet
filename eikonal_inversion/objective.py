"""Arrival-difference objective and analytic chain rule, with no neural network."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
import logging
import resource
import time

import numpy as np
from scipy.special import expit

from .data import Event, Grid
from .solver import Solver


def _source_job(arguments: tuple) -> tuple[np.ndarray, np.ndarray | None]:
    solver, slowness, source, receivers, coefficients = arguments
    tape = solver.solve(slowness, source)
    times = solver.sample(tape, receivers, source)
    gradient = None if coefficients is None else solver.backward(tape, receivers, source, coefficients)
    return times, gradient


def regularization(a: np.ndarray, grid: Grid, distance_weighted: bool = False) -> tuple:
    """Unique face neighbors on a, dimensionless relative-slowness prior."""
    sigmoid = expit(a)
    slowness = grid.minimum + (grid.maximum-grid.minimum)*sigmoid
    derivative = (grid.maximum-grid.minimum)*sigmoid*(1-sigmoid)
    spatial = 0.
    spatial_gradient = np.zeros_like(a)
    count = sum(np.diff(a, axis=axis).size for axis in range(3))
    if not count:
        raise ValueError('Spatial regularization requires at least two neighboring voxels.')
    for axis in range(3):
        left, right = [slice(None)]*3, [slice(None)]*3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        delta = a[left]-a[right]
        # Normalize by geometric-mean spacing, retaining a dimensionless term.
        factor = (np.prod(grid.spacing)**(1/3)/grid.spacing[axis])**2 if distance_weighted else 1.
        spatial += factor*np.sum(delta*delta)/count
        spatial_gradient[left] += 2*factor*delta/count
        spatial_gradient[right] -= 2*factor*delta/count
    relative = (slowness-grid.reference)/grid.reference
    prior = float(np.mean(relative**2))
    prior_gradient = 2*relative/grid.reference*derivative/a.size
    return slowness, derivative, float(spatial), prior, spatial_gradient, prior_gradient


@dataclass
class Evaluation:
    metrics: dict
    gradient: np.ndarray | None
    arrival_gradient: np.ndarray | None
    predicted: list[np.ndarray]
    residuals: list[np.ndarray]


class Objective:
    """Bounded-memory source-parallel FMM and adjoint aggregation.

    In station mode, forward fields are recomputed for the adjoint, rather than
    retaining every 3-D tape in RAM. One adjoint per unique source aggregates all
    receiver coefficients. No separate adjoint is run for every station pair.
    """
    def __init__(self, grid: Grid, events: list[Event], config: dict, mode: str = 'events'):
        if not events:
            raise ValueError('An objective requires at least one event.')
        self.grid, self.events, self.config, self.mode = grid, events, config, mode
        if mode not in ('events', 'stations'):
            raise ValueError('Source mode must be events or verified stations.')
        self.solver = Solver(grid.shape, grid.origin, grid.spacing, config['solver']['refinement'], config['device'])
        weighting = config['arrival_weighting']
        if weighting not in ('events', 'pairs'):
            raise ValueError('arrival_weighting must be events or pairs.')
        total_pairs = sum(e.n_pairs for e in events)
        self.pair_weights = [1/(len(events)*e.n_pairs) if weighting == 'events' else 1/total_pairs for e in events]
        self.groups: list[tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]] = []
        if mode == 'events':
            self.groups = [(e.source, e.receivers, [(i, s) for s in range(len(e.stations))])
                           for i, e in enumerate(events)]
        else:
            grouped = {}
            for i, event in enumerate(events):
                for s, (sid, xyz) in enumerate(zip(event.stations, event.receivers)):
                    # Preserve station relocations, never merge unequal coordinates.
                    key = (sid, *xyz.tolist())
                    grouped.setdefault(key, []).append((i, s))
            for key, entries in sorted(grouped.items()):
                self.groups.append((np.asarray(key[1:]), np.array([events[i].source for i, _ in entries]), entries))
        budget = float(config['solver']['memory_budget_mb'])*1024**2
        estimate = self.solver.estimated_bytes_per_solve
        if budget < estimate:
            raise ValueError(f'Solver RAM budget too small: estimated {estimate/1024**2:.1f} MB per source.')
        self.workers = min(int(config['solver']['workers']), os.cpu_count() or 1, max(1, int(budget//estimate)), len(self.groups))
        if config['device'] == 'gpu':
            self.workers = 1  # one CUDA context; parallel source workers are a CPU option
        if self.workers < 1:
            raise ValueError('workers must be positive.')
        self.executor = ProcessPoolExecutor(self.workers) if self.workers > 1 else None
        self.solve_count = 0
        self.gpu_backend = None
        if config['device'] == 'gpu':
            from .cuda_batch import Backend
            self.gpu_backend = Backend(self.solver, self.groups,
                                       config['solver'].get('gpu_batch_size', 32), config['solver']['memory_budget_mb'])

    def close(self) -> None:
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
        if self.gpu_backend is not None:
            self.gpu_backend.geometry.clear()

    def _jobs(self, slowness: np.ndarray, coefficients: list[np.ndarray] | None = None):
        # Submit batches only; pending tasks cannot accumulate an entire dataset of tapes.
        logger = logging.getLogger('arrival_inversion')
        phase = 'adjoint' if coefficients is not None else 'forward'
        count = len(self.groups)
        last_report = time.monotonic()
        if count > 20:
            logger.info('Eikonal %s: sources 0/%d; device=%s; workers=%d', phase, count, self.config['device'], self.workers)
        if self.gpu_backend is not None:
            for start, end, results in self.gpu_backend.jobs(slowness, coefficients):
                self.solve_count += end-start
                if count > 20 and (time.monotonic()-last_report >= 5 or end == count):
                    logger.info('Eikonal %s: sources %d/%d; device=gpu; batch_size=%d',
                                phase, end, count, self.gpu_backend.batch_size)
                    last_report = time.monotonic()
                yield from results
            return
        for start in range(0, len(self.groups), self.workers):
            args = [(self.solver, slowness, source, receivers,
                     None if coefficients is None else coefficients[k])
                    for k, (source, receivers, _) in enumerate(self.groups[start:start+self.workers], start)]
            results = list(self.executor.map(_source_job, args)) if self.executor else [_source_job(arg) for arg in args]
            self.solve_count += len(args)
            completed = start+len(args)
            if count > 20 and (time.monotonic()-last_report >= 5 or completed == count):
                logger.info('Eikonal %s: sources %d/%d; device=%s', phase, completed, count, self.config['device'])
                last_report = time.monotonic()
            yield from results

    def predictions(self, slowness: np.ndarray) -> list[np.ndarray]:
        times = [np.zeros(len(e.stations)) for e in self.events]
        for (_, _, entries), (values, _) in zip(self.groups, self._jobs(slowness)):
            for (event, station), value in zip(entries, values):
                times[event][station] = value
        return [t[e.pair_i]-t[e.pair_j] for t, e in zip(times, self.events)]

    def pullback(self, slowness: np.ndarray, pair_coefficients: list[np.ndarray]) -> np.ndarray:
        receiver_coefficients = []
        for event, coefficients in zip(self.events, pair_coefficients):
            values = np.zeros(len(event.stations))
            np.add.at(values, event.pair_i, coefficients)
            np.add.at(values, event.pair_j, -coefficients)
            receiver_coefficients.append(values)
        grouped_coefficients = [np.array([receiver_coefficients[e][s] for e, s in entries])
                                for _, _, entries in self.groups]
        result = np.zeros(self.grid.shape)
        for _, gradient in self._jobs(slowness, grouped_coefficients):
            result += gradient
        return result

    def evaluate(self, a: np.ndarray, lambda1: float = 0., lambda2: float = 0., gradient: bool = True) -> Evaluation:
        start = time.perf_counter()
        a = np.asarray(a).reshape(self.grid.shape)
        if not np.isfinite(a).all() or min(lambda1, lambda2) < 0:
            raise ValueError('Finite parameters and nonnegative regularization coefficients required.')
        s, derivative, spatial, prior, grad_spatial, grad_prior = regularization(
            a, self.grid, self.config['distance_weighted_spatial'])
        gradient_s = None
        fused = self.gpu_backend is not None and self.mode == 'events'
        if fused:
            predicted, residuals, arrival, gradient_s = self.gpu_backend.event_evaluation(s, self.events, self.pair_weights, gradient)
            self.solve_count += len(self.events)
        else:
            predicted = self.predictions(s)
            residuals = [e.observed-p for e, p in zip(self.events, predicted)]
            arrival = float(sum(w*np.sum(r*r) for w, r in zip(self.pair_weights, residuals)))
        arrival_gradient = None
        total_gradient = None
        if gradient:
            arrival_gradient = (gradient_s if fused else self.pullback(s, [-2*w*r for w, r in zip(self.pair_weights, residuals)]))*derivative
            total_gradient = arrival_gradient + lambda1*grad_spatial + lambda2*grad_prior
            if not np.isfinite(total_gradient).all():
                raise FloatingPointError('Non-finite discrete-adjoint gradient.')
        metrics = dict(arrival=arrival, spatial=spatial, prior=prior,
                       weighted_spatial=lambda1*spatial, weighted_prior=lambda2*prior,
                       total=arrival+lambda1*spatial+lambda2*prior,
                       rmse_s=math_sqrt(arrival), rmse_ms=1000*math_sqrt(arrival),
                       gradient_norm=None if total_gradient is None else float(np.linalg.norm(total_gradient)),
                       data_gradient_norm=None if arrival_gradient is None else float(np.linalg.norm(arrival_gradient)),
                       spatial_gradient_norm=float(np.linalg.norm(grad_spatial)),
                       prior_gradient_norm=float(np.linalg.norm(grad_prior)),
                       weighted_spatial_gradient_norm=float(lambda1*np.linalg.norm(grad_spatial)),
                       weighted_prior_gradient_norm=float(lambda2*np.linalg.norm(grad_prior)),
                       lambda1=lambda1, lambda2=lambda2, events=len(self.events),
                       pairs=sum(e.n_pairs for e in self.events), source_mode=self.mode,
                       device=self.config['device'],
                       source_workers=self.workers,
                       gpu_batch_size=0 if self.gpu_backend is None else self.gpu_backend.batch_size,
                       estimated_source_memory_mb=self.solver.estimated_bytes_per_solve/1024**2,
                       process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                       elapsed_s=time.perf_counter()-start)
        return Evaluation(metrics, total_gradient, arrival_gradient, predicted, residuals)

    def sensitivity(self, a: np.ndarray, probes: int, seed: int) -> np.ndarray:
        """Hutchinson estimate diag(J^T W J) in a coordinates, data term only.

        Unlike a loss gradient, sensitivity does not vanish when residuals vanish.
        Probe count/seed are saved so sampling uncertainty is explicit.
        """
        s, derivative, *_ = regularization(a, self.grid)
        rng = np.random.default_rng(seed)
        result = np.zeros(self.grid.shape)
        for _ in range(probes):
            coefficients = [rng.choice([-1., 1.], e.n_pairs)*np.sqrt(w)
                            for e, w in zip(self.events, self.pair_weights)]
            gradient = self.pullback(s, coefficients)*derivative
            result += gradient**2/probes
        return result


def math_sqrt(value: float) -> float:
    return float(np.sqrt(max(0., value)))
