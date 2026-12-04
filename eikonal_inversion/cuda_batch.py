"""Bounded-memory source batching for the existing float64 CUDA Eikonal stencil.

Each source has its own travel-time field and seed patch. The slowness field is
shared. Batch execution changes neither the Godunov equations nor the source
initialization, receiver interpolation, precision or convergence tolerances.
Only fixed geometry is cached; slowness/times are recomputed each evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time

import numpy as np
import torch

from .cuda_solver import require_cuda, shifted
from .solver import interpolation


def neighbors(times, bound: float):
    minus = torch.stack([shifted(times, axis+1, -1, bound) for axis in range(3)])
    plus = torch.stack([shifted(times, axis+1, 1, bound) for axis in range(3)])
    return torch.minimum(minus, plus), minus <= plus


def godunov(times, slowness, inverse_h2, bound: float):
    values, _ = neighbors(times, bound)
    ordered, indices = values.sort(dim=0, stable=True)
    inverse = inverse_h2.expand_as(values).gather(0, indices)
    offset = ordered[0]
    relative = ordered-offset
    aa = inverse.cumsum(0); bb = (relative*inverse).cumsum(0)
    cc = (relative.square()*inverse).cumsum(0)-slowness.square()
    roots = offset+(bb+torch.sqrt(torch.clamp(bb.square()-aa*cc, min=0)))/aa
    return torch.where(roots[0] <= ordered[1], roots[0], torch.where(roots[1] <= ordered[2], roots[1], roots[2]))


class Geometry:
    """Fixed source seeds and padded receiver interpolation, cached on CUDA."""
    def __init__(self, solver, groups):
        self.shape = solver.shape
        self.batch = len(groups)
        self.counts = [len(receivers) for _, receivers, _ in groups]
        self.max_receivers = max(self.counts)
        seed_ids, seed_weights, distances = [], [], []
        receiver_ids = np.zeros((self.batch, self.max_receivers, 8), dtype=np.int64)
        receiver_weights = np.zeros_like(receiver_ids, dtype=float)
        for b, (source, receivers, _) in enumerate(groups):
            source_index = (source-solver.origin)/solver.spacing
            ids, weights = interpolation(source_index, solver.shape)
            seed_ids.append(ids); seed_weights.append(weights)
            distances.append(np.linalg.norm((np.asarray(np.unravel_index(ids, solver.shape)).T-source_index)*solver.spacing, axis=1))
            for r, receiver in enumerate(receivers):
                if not np.array_equal(receiver, source):
                    ids, weights = interpolation((receiver-solver.origin)/solver.spacing, solver.shape)
                    receiver_ids[b, r] = ids; receiver_weights[b, r] = weights
        self.ids = torch.as_tensor(np.asarray(seed_ids), device='cuda')
        self.weights = torch.as_tensor(np.asarray(seed_weights), device='cuda', dtype=torch.float64)
        self.distances = torch.as_tensor(np.asarray(distances), device='cuda', dtype=torch.float64)
        self.receiver_ids = torch.as_tensor(receiver_ids, device='cuda')
        self.receiver_weights = torch.as_tensor(receiver_weights, device='cuda')

    def sample(self, times) -> list[np.ndarray]:
        values = times.flatten(1).gather(1, self.receiver_ids.reshape(self.batch, -1))
        values = (values.reshape_as(self.receiver_weights)*self.receiver_weights).sum(-1).cpu().numpy()
        return [values[b, :count] for b, count in enumerate(self.counts)]

    def forcing(self, coefficients: list[np.ndarray]):
        values = np.zeros((self.batch, self.max_receivers))
        for b, coefficient in enumerate(coefficients): values[b, :self.counts[b]] = coefficient
        contributions = self.receiver_weights*torch.as_tensor(values, device='cuda').unsqueeze(-1)
        forcing = torch.zeros((self.batch, *self.shape), device='cuda', dtype=torch.float64)
        forcing.flatten(1).scatter_add_(1, self.receiver_ids.reshape(self.batch, -1), contributions.reshape(self.batch, -1))
        return forcing


@dataclass
class Tape:
    times: torch.Tensor
    coefficients: torch.Tensor
    minus: torch.Tensor
    ds: torch.Tensor
    geometry: Geometry
    maximum: int

    def adjoint(self, forcing):
        adjoint = forcing.clone()
        for iteration in range(self.maximum):
            propagated = torch.zeros_like(adjoint)
            for axis in range(3):
                contribution = self.coefficients[axis]*adjoint
                left = torch.where(self.minus[axis], contribution, 0.)
                right = torch.where(self.minus[axis], 0., contribution)
                propagated += shifted(left, axis+1, 1, 0.)+shifted(right, axis+1, -1, 0.)
            updated = forcing+propagated
            if iteration % 8 == 7 or iteration == self.maximum-1:
                change = (updated-adjoint).abs().flatten(1).amax(1)
                scale = updated.abs().flatten(1).amax(1).clamp(min=1.)
                if bool((change <= 1e-12*scale).all()):
                    adjoint = updated; break
            adjoint = updated
        else: raise RuntimeError('Batched CUDA adjoint did not converge; no gradient returned.')
        gradient = adjoint*self.ds
        g = self.geometry
        seed_grad = adjoint.flatten(1).gather(1, g.ids)*g.distances*.5
        gradient.flatten(1).scatter_add_(1, g.ids, seed_grad+g.weights*seed_grad.sum(1, keepdim=True))
        return gradient


def solve(slowness, geometry: Geometry, spacing: np.ndarray) -> Tape:
    """Solve all independent sources in a batch to the original 1e-12 tolerance."""
    g = geometry
    s = slowness.unsqueeze(0)
    seed_s = slowness.flatten()[g.ids]
    source_s = (seed_s*g.weights).sum(1, keepdim=True)
    seed_times = .5*g.distances*(seed_s+source_s)
    bound = float(s.max())*(np.dot(np.asarray(g.shape)-1, spacing)+2*np.sum(spacing))+1.
    times = torch.full((g.batch, *g.shape), bound, dtype=torch.float64, device='cuda')
    times.flatten(1).scatter_(1, g.ids, seed_times)
    inverse = s.new_tensor(1/np.asarray(spacing)**2).reshape(3, 1, 1, 1, 1)
    maximum = max(128, 2*slowness.numel())
    for iteration in range(maximum):
        updated = torch.minimum(times, godunov(times, s, inverse, bound))
        updated.flatten(1).scatter_(1, g.ids, seed_times)
        if iteration % 8 == 7 or iteration == maximum-1:
            if float((updated-times).abs().max()) <= 1e-12:
                times = updated; break
        times = updated
    else: raise RuntimeError('Batched CUDA Eikonal did not converge; no gradient returned.')
    parents, minus = neighbors(times, bound)
    q = (times-parents).clamp(min=0)*inverse
    denominator = q.sum(0).clamp(min=torch.finfo(s.dtype).tiny)
    coefficients = q/denominator
    for axis in range(3): coefficients[axis].flatten(1).scatter_(1, g.ids, 0.)
    ds = s/denominator; ds.flatten(1).scatter_(1, g.ids, 0.)
    return Tape(times, coefficients, minus, ds, g, maximum)


class Backend:
    """Reusable geometry, a shared slowness upload and bounded concurrent sources."""
    def __init__(self, solver, groups, requested_batch_size: int, memory_budget_mb: float):
        require_cuda()
        if type(requested_batch_size) is not int or requested_batch_size < 1:
            raise ValueError('solver.gpu_batch_size must be a positive integer.')
        free, _ = torch.cuda.mem_get_info()
        reusable = torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        # Allow ample space for sort/quadratic/adjoint temporaries, not just tapes.
        estimate = int(np.prod(solver.shape))*4096
        budget = min(memory_budget_mb*1024**2, .7*(free+reusable))
        if budget < estimate:
            raise ValueError('Insufficient CUDA memory budget for one Eikonal source.')
        self.batch_size = min(requested_batch_size, len(groups), max(1, int(budget//estimate)))
        self.solver, self.groups = solver, groups
        self.geometry = {}

    def batches(self, slowness: np.ndarray):
        node_s = torch.as_tensor(self.solver.nodes(slowness), dtype=torch.float64, device='cuda')
        if not bool(torch.isfinite(node_s).all()) or not bool((node_s > 0).all()):
            raise ValueError('Finite positive slowness required.')
        for start in range(0, len(self.groups), self.batch_size):
            end = min(start+self.batch_size, len(self.groups))
            if start not in self.geometry: self.geometry[start] = Geometry(self.solver, self.groups[start:end])
            geometry = self.geometry[start]
            yield start, end, geometry, solve(node_s, geometry, self.solver.spacing)

    def jobs(self, slowness: np.ndarray, coefficients=None):
        for start, end, geometry, tape in self.batches(slowness):
            times = geometry.sample(tape.times)
            gradients = None
            if coefficients is not None:
                gradients = tape.adjoint(geometry.forcing(coefficients[start:end])).cpu().numpy()
            results = [(times[b], None if gradients is None else self.solver.cells_adjoint(gradients[b]))
                       for b in range(end-start)]
            yield start, end, results

    def event_evaluation(self, slowness: np.ndarray, events, pair_weights, gradient: bool):
        """Forward and adjoint on the same live batch tape, without another FMM."""
        predicted, residuals = [], []
        arrival = 0.
        node_gradient = torch.zeros(self.solver.shape, device='cuda', dtype=torch.float64) if gradient else None
        logger = logging.getLogger('arrival_inversion'); last_report = time.monotonic()
        if len(events) > 20:
            logger.info('CUDA batched %s: sources 0/%d; batch_size=%d', 'forward/adjoint' if gradient else 'forward', len(events), self.batch_size)
        for start, end, geometry, tape in self.batches(slowness):
            times = geometry.sample(tape.times)
            coefficients = []
            for local, index in enumerate(range(start, end)):
                event, weight = events[index], pair_weights[index]
                prediction = times[local][event.pair_i]-times[local][event.pair_j]
                residual = event.observed-prediction
                predicted.append(prediction); residuals.append(residual)
                arrival += weight*np.sum(residual*residual)
                if gradient:
                    forcing = np.zeros(len(event.stations))
                    np.add.at(forcing, event.pair_i, -2*weight*residual)
                    np.add.at(forcing, event.pair_j, 2*weight*residual)
                    coefficients.append(forcing)
            if gradient: node_gradient += tape.adjoint(geometry.forcing(coefficients)).sum(0)
            if len(events) > 20 and (time.monotonic()-last_report >= 5 or end == len(events)):
                logger.info('CUDA batched %s: sources %d/%d; batch_size=%d', 'forward/adjoint' if gradient else 'forward', end, len(events), self.batch_size)
                last_report = time.monotonic()
        gradient_s = None if node_gradient is None else self.solver.cells_adjoint(node_gradient.cpu().numpy())
        return predicted, residuals, float(arrival), gradient_s
