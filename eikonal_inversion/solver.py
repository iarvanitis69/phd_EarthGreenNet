"""Pure NumPy first-order Godunov Fast Marching and its discrete adjoint.

No neural framework is imported. This is an independent discretization, not a
port of the second-order Julia reference implementation. The off-grid source
is a virtual zero-time point. Its containing vertices are initialized by local
trapezoidal slowness quadrature; this approximation converges with refinement.
All derivatives of those seeds and of receiver interpolation are included.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math

import numpy as np


def interpolation(point: np.ndarray, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Trilinear vertex interpolation; no extrapolation outside the domain."""
    point = np.asarray(point, dtype=float)
    if (point.shape != (3,) or not np.isfinite(point).all() or min(shape) < 2
            or (point < -1e-9).any() or (point > np.asarray(shape)-1+1e-9).any()):
        raise ValueError(f'Source/receiver outside Eikonal domain: {point}')
    point = np.clip(point, 0, np.asarray(shape)-1)
    base = np.minimum(np.floor(point).astype(int), np.asarray(shape)-2)
    fraction = point-base
    bits = np.array(list(itertools.product((0, 1), repeat=3)))
    indices = np.ravel_multi_index((base+bits).T, shape)
    weights = np.prod(np.where(bits, fraction, 1-fraction), axis=1)
    return indices, weights


@dataclass
class Tape:
    times: np.ndarray
    order: list[int]
    parents: np.ndarray
    weights: np.ndarray
    ds: np.ndarray
    seeds: np.ndarray
    source_weights: np.ndarray
    distances: np.ndarray

    def adjoint(self, receiver_gradient: np.ndarray) -> np.ndarray:
        """Transpose the causal discrete Eikonal Jacobian, including source seeds."""
        adjoint = np.asarray(receiver_gradient, dtype=float).ravel().copy()
        gradient = np.zeros_like(adjoint)
        for index in reversed(self.order[len(self.seeds):]):
            value = adjoint[index]
            gradient[index] += value*self.ds[index]
            for parent, weight in zip(self.parents[index], self.weights[index]):
                if parent >= 0:
                    adjoint[parent] += value*weight
        seed_gradient = adjoint[self.seeds]*self.distances*.5
        gradient[self.seeds] += seed_gradient + self.source_weights*seed_gradient.sum()
        return gradient.reshape(self.times.shape)


def march(slowness: np.ndarray, source_index: np.ndarray, spacing: np.ndarray) -> Tape:
    """Solve sum((T-min_axis_neighbor(T))/h)^2=S^2 using accepted upwind nodes."""
    slowness = np.asarray(slowness, dtype=float)
    shape = slowness.shape
    spacing = np.asarray(spacing, dtype=float)
    if (slowness.ndim != 3 or min(shape) < 2 or not np.isfinite(slowness).all()
            or (slowness <= 0).any() or spacing.shape != (3,)
            or not np.isfinite(spacing).all() or (spacing <= 0).any()):
        raise ValueError('FMM requires finite positive 3-D slowness and three positive spacings.')
    seeds, source_weights = interpolation(source_index, shape)
    flat = slowness.ravel()
    count = flat.size
    times = np.full(count, np.inf)
    accepted = np.zeros(count, dtype=bool)
    parents = np.full((count, 3), -1, dtype=np.int64)
    weights = np.zeros((count, 3))
    ds = np.zeros(count)
    distances = np.linalg.norm((np.asarray(np.unravel_index(seeds, shape)).T-source_index)*spacing, axis=1)
    times[seeds] = distances*.5*(flat[seeds] + flat[seeds] @ source_weights)
    accepted[seeds] = True
    order = list(seeds)
    heap: list[tuple[float, int]] = []
    strides = (shape[1]*shape[2], shape[2], 1)
    inv_h2 = 1/spacing**2

    def coordinate(index: int) -> tuple:
        i, rem = divmod(index, strides[0])
        j, k = divmod(rem, strides[1])
        return i, j, k

    def neighbors(index: int):
        coord = coordinate(index)
        for axis, stride in enumerate(strides):
            if coord[axis] > 0:
                yield index-stride
            if coord[axis]+1 < shape[axis]:
                yield index+stride

    def update(index: int) -> None:
        coord = coordinate(index)
        values = []
        for axis, stride in enumerate(strides):
            best = -1
            if coord[axis] > 0 and accepted[index-stride]:
                best = index-stride
            if coord[axis]+1 < shape[axis] and accepted[index+stride]:
                other = index+stride
                if best == -1 or (times[other], other) < (times[best], best):
                    best = other
            if best != -1:
                values.append((times[best], inv_h2[axis], best))
        values.sort()
        if not values:
            return
        offset = values[0][0]
        aa = bb = cc = 0.
        active = []
        for value, factor, parent in values:
            active.append((value, factor, parent))
            shift = value-offset
            aa += factor
            bb += shift*factor
            cc += shift*shift*factor
            root = offset+(bb+math.sqrt(max(0., bb*bb-aa*(cc-flat[index]**2))))/aa
            if len(active) == len(values) or root <= values[len(active)][0]:
                break
        if root < times[index]:
            times[index] = root
            parents[index] = -1
            weights[index] = 0
            denominator = sum((root-value)*factor for value, factor, _ in active)
            if denominator <= 0:
                raise RuntimeError('Non-causal Eikonal stencil.')
            for slot, (value, factor, parent) in enumerate(active):
                parents[index, slot] = parent
                weights[index, slot] = (root-value)*factor/denominator
            ds[index] = flat[index]/denominator
            heapq.heappush(heap, (root, index))

    for seed in seeds:
        for neighbor in neighbors(int(seed)):
            if not accepted[neighbor]:
                update(neighbor)
    while heap:
        time, index = heapq.heappop(heap)
        if accepted[index] or time != times[index]:
            continue
        accepted[index] = True
        order.append(index)
        for neighbor in neighbors(index):
            if not accepted[neighbor]:
                update(neighbor)
    if not accepted.all() or not np.isfinite(times).all():
        raise RuntimeError('FMM did not reach all nodes.')
    return Tape(times.reshape(shape), order, parents, weights, ds, seeds, source_weights, distances)


class Solver:
    """Map cell-centered unknowns to a possibly refined vertex solver grid.

    Linear interpolation has constant boundary extension. Refinement adds
    numerical vertices only; the inversion still has exactly Nx*Ny*Nz unknowns.
    The transpose interpolation is applied analytically in the adjoint.
    """
    def __init__(self, shape: tuple, origin: np.ndarray, spacing: np.ndarray, refinement: int = 1, device: str = 'cpu'):
        if int(refinement) != refinement or refinement < 1:
            raise ValueError('solver.refinement must be a positive integer.')
        self.cell_shape = tuple(shape)
        self.device = device
        if device == 'gpu':
            from .cuda_solver import require_cuda
            require_cuda()
        elif device != 'cpu':
            raise ValueError('device must be cpu or gpu.')
        self.origin = np.asarray(origin, dtype=float)
        self.spacing = np.asarray(spacing, dtype=float)/refinement
        self.shape = tuple(int(n*refinement+1) for n in shape)
        self.maps = []
        for n in shape:
            positions = np.clip(np.arange(n*refinement+1)/refinement-.5, 0, n-1)
            lo = np.floor(positions).astype(int)
            hi = np.minimum(lo+1, n-1)
            weight = positions-lo
            matrix = np.zeros((len(positions), n))
            matrix[np.arange(len(positions)), lo] += 1-weight
            matrix[np.arange(len(positions)), hi] += weight
            self.maps.append(matrix)

    def nodes(self, slowness: np.ndarray) -> np.ndarray:
        return np.einsum('ai,bj,ck,ijk->abc', *self.maps, slowness, optimize=True)

    def cells_adjoint(self, node_gradient: np.ndarray) -> np.ndarray:
        return np.einsum('ai,bj,ck,abc->ijk', *self.maps, node_gradient, optimize=True)

    def solve(self, slowness: np.ndarray, source: np.ndarray) -> Tape:
        if self.device == 'gpu':
            from .cuda_solver import cuda_march
            return cuda_march(self.nodes(slowness), (source-self.origin)/self.spacing, self.spacing)
        return march(self.nodes(slowness), (source-self.origin)/self.spacing, self.spacing)

    def sample(self, tape: Tape, receivers: np.ndarray, source: np.ndarray) -> np.ndarray:
        if self.device == 'gpu':
            return tape.sample(receivers, source, self.origin, self.spacing)
        result = []
        for receiver in receivers:
            if np.array_equal(receiver, source):
                result.append(0.)  # virtual point-source boundary condition
            else:
                ids, weights = interpolation((receiver-self.origin)/self.spacing, self.shape)
                result.append(tape.times.ravel()[ids] @ weights)
        return np.asarray(result)

    def backward(self, tape: Tape, receivers: np.ndarray, source: np.ndarray,
                 coefficients: np.ndarray) -> np.ndarray:
        adjoint = np.zeros(self.shape)
        for receiver, value in zip(receivers, coefficients):
            if not np.array_equal(receiver, source):
                ids, weights = interpolation((receiver-self.origin)/self.spacing, self.shape)
                np.add.at(adjoint.ravel(), ids, weights*value)
        return self.cells_adjoint(tape.adjoint(adjoint))

    @property
    def estimated_bytes_per_solve(self) -> int:
        # Conservative allowance for tape, heap, Python ints/tuples and temporaries.
        return int(np.prod(self.shape)*1024)
