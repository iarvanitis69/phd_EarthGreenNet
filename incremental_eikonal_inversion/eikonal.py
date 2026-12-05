"""First-order Godunov FMM and dependency-based dynamic repair, without adjoints.

Increases invalidate changed nodes AND every descendant of the old upwind
stencil. Decreases can discover new paths outside the old dependency cone, so
repair also propagates improving labels into previously unaffected nodes.
Moved sources, excessive invalidation or a failed residual check use full FMM.
No stale time field is accepted as a solution for a changed model.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import heapq
import itertools
import math
import time
import numpy as np
from scipy import sparse
from eikonal_inversion.solver import interpolation
from .state import ModelState, Transaction


@dataclass(frozen=True)
class Field:
    times: np.ndarray
    nodal_slowness: np.ndarray
    parents: np.ndarray
    source: np.ndarray
    key: str
    mode: str
    recomputed: np.ndarray
    wall_s: float
    reason: str = ''


class Eikonal:
    """Independent forward solver; bounded immutable LRU and sparse cell mapping."""
    def __init__(self, grid, settings: dict):
        self.grid = grid
        self.settings = settings
        self.device = 'cpu'
        self.origin = grid.origin
        r = settings['refinement']
        self.spacing = grid.spacing / r
        self.shape = tuple(int(n * r + 1) for n in grid.shape)
        self.strides = (self.shape[1] * self.shape[2], self.shape[2], 1)
        self.inv_h2 = 1 / self.spacing**2
        maps = []
        for n in grid.shape:
            q = np.clip(np.arange(n*r+1)/r-.5, 0, n-1)
            lo = np.floor(q).astype(int); hi = np.minimum(lo+1, n-1); w = q-lo
            m = sparse.coo_matrix((np.r_[1-w, w], (np.tile(np.arange(len(q)), 2), np.r_[lo, hi])),
                                  shape=(len(q), n)).tocsr()
            m.eliminate_zeros(); maps.append(m)
        self.cell_map = sparse.kron(sparse.kron(maps[0], maps[1]), maps[2], format='csr')
        self.cell_columns = self.cell_map.tocsc()
        self.cache: OrderedDict[str, Field] = OrderedDict()
        self.stats = dict(full_solves=0, incremental_solves=0, cache_hits=0, reused_nodes=0,
                          recomputed_nodes=0, fallback_solves=0, wall_s=0.)
        estimate = int(np.prod(self.shape)) * 128 * (settings['cache_entries'] + 3)
        if estimate > settings['max_memory_mb'] * 1024**2:
            raise MemoryError('Time-field cache and work arrays exceed the configured conservative RAM budget')

    def neighbors(self, index: int):
        coord = np.unravel_index(index, self.shape)
        for axis, stride in enumerate(self.strides):
            if coord[axis] > 0:
                yield index-stride
            if coord[axis]+1 < self.shape[axis]:
                yield index+stride

    def stencil(self, index: int, times: np.ndarray, slowness: np.ndarray,
                accepted: np.ndarray | None = None) -> tuple[float, tuple[int, ...]]:
        """Anisotropic Cartesian upwind quadratic; tie order is deterministic."""
        coord = np.unravel_index(index, self.shape)
        values = []
        for axis, stride in enumerate(self.strides):
            candidates = []
            if coord[axis] > 0:
                candidates.append(index-stride)
            if coord[axis]+1 < self.shape[axis]:
                candidates.append(index+stride)
            candidates = [i for i in candidates if np.isfinite(times[i]) and (accepted is None or accepted[i])]
            if candidates:
                p = min(candidates, key=lambda i: (times[i], i))
                values.append((times[p], self.inv_h2[axis], p))
        values.sort()
        if not values:
            return np.inf, ()
        offset = values[0][0]; aa = bb = cc = 0.; parents = []
        for k, (t, factor, p) in enumerate(values):
            parents.append(p); shift = t-offset
            aa += factor; bb += shift*factor; cc += shift**2*factor
            root = offset+(bb+math.sqrt(max(0., bb*bb-aa*(cc-slowness[index]**2))))/aa
            if k+1 == len(values) or root <= values[k+1][0]:
                return float(root), tuple(parents)
        raise RuntimeError('No causal Godunov root')

    def seeds(self, source: np.ndarray, slow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = (source-self.origin)/self.spacing
        ids, weights = interpolation(q, self.shape)
        distance = np.linalg.norm((np.asarray(np.unravel_index(ids, self.shape)).T-q)*self.spacing, axis=1)
        return ids, distance * .5 * (slow[ids] + slow[ids] @ weights)

    def full(self, nodes: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference full FMM, with off-grid source quadrature and no derivatives."""
        s = nodes.ravel(); n = len(s)
        times = np.full(n, np.inf); parents = np.full((n, 3), -1, dtype=np.int64)
        accepted = np.zeros(n, dtype=bool)
        ids, values = self.seeds(source, s); times[ids] = values; accepted[ids] = True
        heap = []

        def update(i):
            if accepted[i]:
                return
            value, ps = self.stencil(i, times, s, accepted)
            if value < times[i]:
                times[i] = value; parents[i] = -1; parents[i, :len(ps)] = ps
                heapq.heappush(heap, (value, i))

        for seed in ids:
            for other in self.neighbors(int(seed)):
                update(other)
        while heap:
            value, i = heapq.heappop(heap)
            if accepted[i] or value != times[i]:
                continue
            accepted[i] = True
            for other in self.neighbors(i):
                update(other)
        if not accepted.all() or not np.isfinite(times).all():
            raise RuntimeError('Full Eikonal did not reach all nodes')
        return times, parents, np.ones(n, dtype=bool)

    def repair(self, previous: Field, nodes: np.ndarray, source: np.ndarray):
        """Invalidate old dependency descendants, then propagate exact new labels."""
        s = nodes.ravel(); changed = np.flatnonzero(s != previous.nodal_slowness.ravel())
        n = len(s); invalid = np.zeros(n, dtype=bool)
        ids, seed_values = self.seeds(source, s)
        roots = set(changed.tolist())
        # Source interpolation couples all eight seeds to every source-cell node.
        roots.update(int(i) for i, t in zip(ids, seed_values) if t != previous.times.ravel()[i])
        children = [[] for _ in range(n)]
        for child, ps in enumerate(previous.parents):
            for p in ps:
                if p >= 0:
                    children[p].append(child)
        queue = deque(roots)
        while queue:
            i = queue.popleft()
            if invalid[i]:
                continue
            invalid[i] = True; queue.extend(children[i])
        if invalid.mean() > self.settings['invalidation_fallback_fraction']:
            return (*self.full(nodes, source), 'full', 'large dependency cone')
        times = previous.times.ravel().copy(); parents = previous.parents.copy()
        times[invalid] = np.inf; parents[invalid] = -1
        seed_mask = np.zeros(n, dtype=bool); seed_mask[ids] = True
        times[ids] = seed_values; parents[ids] = -1
        recomputed = invalid.copy(); heap = []
        tol = self.settings['update_tolerance_s']

        def update(i):
            if seed_mask[i]:
                return
            value, ps = self.stencil(i, times, s)
            if value < times[i]-tol:
                times[i] = value; parents[i] = -1; parents[i, :len(ps)] = ps
                recomputed[i] = True
                heapq.heappush(heap, (value, i))

        for i in np.flatnonzero(invalid & ~seed_mask):
            update(int(i))
        for seed in ids:
            for other in self.neighbors(int(seed)):
                update(other)
        updates = 0
        while heap:
            value, i = heapq.heappop(heap)
            if value != times[i]:
                continue
            updates += 1
            if updates > n*self.settings['max_relaxations_per_node']:
                return (*self.full(nodes, source), 'full', 'repair relaxation budget')
            for other in self.neighbors(i):
                update(other)
        # This residual certifies both increases and decreases, not only improvement.
        valid = np.isfinite(times).all()
        for i in np.flatnonzero(~seed_mask):
            value, ps = self.stencil(int(i), times, s)
            if not np.isfinite(value) or abs(value-times[i]) > max(10*tol, 1e-10):
                valid = False; break
            parents[i] = -1; parents[i, :len(ps)] = ps
        if not valid:
            return (*self.full(nodes, source), 'full', 'repair residual failed')
        return times, parents, recomputed, 'incremental', ''

    def node_values(self, model: ModelState | Transaction) -> np.ndarray:
        """Apply sparse trial deltas; no copy of global a/A/N or ray dictionaries."""
        if isinstance(model, ModelState):
            return np.asarray(self.cell_map @ model.slowness.ravel()).reshape(self.shape)
        nodes = np.asarray(self.cell_map @ model.base.slowness.ravel())
        ids = np.asarray(list(model.cells), dtype=int)
        if len(ids):
            delta = model.slowness_values(ids)-model.base.slowness.ravel()[ids]
            nodes += self.cell_columns[:, ids] @ delta
        return nodes.reshape(self.shape)

    def solve(self, model: ModelState | Transaction | np.ndarray, source: np.ndarray,
              previous: Field | None = None, *, force_full: bool = False) -> Field:
        """Solve for exact content hash; time-only origin changes never solve again."""
        start = time.perf_counter(); source = np.asarray(source, dtype=float)
        if not self.grid.contains(source):
            raise ValueError('Source outside Eikonal grid')
        nodes = (np.asarray(self.cell_map @ np.asarray(model).ravel()).reshape(self.shape)
                 if isinstance(model, np.ndarray) else self.node_values(model))
        if not np.isfinite(nodes).all() or (nodes <= 0).any():
            raise ValueError('Finite positive slowness required')
        key = hashlib.sha256(nodes.tobytes()+source.tobytes()).hexdigest()
        if not force_full and key in self.cache:
            self.stats['cache_hits'] += 1; self.cache.move_to_end(key)
            return self.cache[key]
        if previous is None and not force_full:
            previous = next((v for v in reversed(self.cache.values())
                             if np.array_equal(v.source, source)), None)
        reason = ''
        if (force_full or not self.settings['incremental'] or previous is None
                or not np.array_equal(previous.source, source)):
            t, p, mask = self.full(nodes, source); mode = 'full'
            if previous is not None and not np.array_equal(previous.source, source):
                reason = 'moved source: full source-boundary reset'
        else:
            t, p, mask, mode, reason = self.repair(previous, nodes, source)
        elapsed = time.perf_counter()-start
        result = Field(t.reshape(self.shape), nodes, p, source.copy(), key, mode,
                       mask.reshape(self.shape), elapsed, reason)
        for array in (result.times, result.nodal_slowness, result.parents, result.source, result.recomputed):
            array.setflags(write=False)
        self.stats[mode+'_solves'] += 1
        self.stats['fallback_solves'] += bool(reason)
        self.stats['recomputed_nodes'] += int(mask.sum())
        self.stats['reused_nodes'] += int(mask.size-mask.sum())
        self.stats['wall_s'] += elapsed
        self.cache[key] = result
        while len(self.cache) > self.settings['cache_entries']:
            self.cache.popitem(last=False)
        return result

    def sample(self, field: Field, receivers: np.ndarray) -> np.ndarray:
        """Trilinear time interpolation, with exact virtual-source value zero."""
        result = []
        for receiver in np.asarray(receivers):
            if np.array_equal(receiver, field.source):
                result.append(0.)
            else:
                ids, w = interpolation((receiver-self.origin)/self.spacing, self.shape)
                result.append(float(field.times.ravel()[ids] @ w))
        return np.asarray(result)
