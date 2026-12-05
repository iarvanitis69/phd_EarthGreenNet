"""Transactional sparse active contributions, with one vote per (event, station).

The initial a=0 is never a vote. Replacing a ray removes its old vote before
adding the new one. Trials overlay touched cells only and cannot commit midway.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias
from math import fsum
import numpy as np
from scipy.special import expit
from .data import Grid, Hypothesis

RayId: TypeAlias = tuple[str, str]


@dataclass(frozen=True)
class Ray:
    event_id: str
    station_id: str
    contribution: float
    path: np.ndarray
    lengths: dict[int, float]
    travel_time: float
    residual: float
    model_version: str = ''
    sampled_slowness: dict[int, float] = field(default_factory=dict)

    @property
    def id(self) -> RayId:
        return self.event_id, self.station_id

    def copied(self) -> 'Ray':
        return Ray(self.event_id, self.station_id, float(self.contribution), self.path.copy(),
                   dict(self.lengths), float(self.travel_time), float(self.residual), self.model_version,
                   dict(self.sampled_slowness))


class ModelState:
    """Committed 3-D fields plus sparse reciprocal ray membership."""
    def __init__(self, grid: Grid):
        self.grid = grid
        self.a = np.zeros(grid.shape)
        self.A = np.zeros(grid.shape)
        self.N = np.zeros(grid.shape, dtype=np.int64)
        self.version = 0
        self.cell_version = np.zeros(grid.shape, dtype=np.int64)
        self.voxel_rays: dict[int, dict[RayId, float]] = {}
        self.rays: dict[RayId, Ray] = {}
        self.hypotheses: dict[str, Hypothesis] = {}
        self.reprocessings: dict[str, int] = {}

    @property
    def slowness(self) -> np.ndarray:
        return self.grid.minimum + (self.grid.maximum - self.grid.minimum) * expit(self.a)

    def transaction(self) -> 'Transaction':
        return Transaction(self)

    def validate(self) -> None:
        """Check both membership directions and recompute every active mean."""
        expected = {}
        for rid, ray in self.rays.items():
            if rid != ray.id:
                raise ValueError('Ray identity mismatch')
            for cell in ray.lengths:
                expected.setdefault(cell, {})[rid] = ray.contribution
        if expected != self.voxel_rays:
            raise ValueError('Ray-to-cell membership mismatch')
        for cell in range(self.a.size):
            values = list(expected.get(cell, {}).values())
            n = len(values); total = fsum(values)
            if self.N.flat[cell] != n or not np.isclose(self.A.flat[cell], total, rtol=0, atol=1e-12):
                raise ValueError('Active contribution count/sum mismatch')
            if not np.isclose(self.a.flat[cell], total / n if n else 0., rtol=0, atol=1e-12):
                raise ValueError('Active contribution average mismatch')


class Transaction:
    """Sparse copy-on-write over a fixed committed model revision."""
    def __init__(self, base: ModelState):
        self.base = base
        self.base_version = base.version
        self.cells: dict[int, dict[RayId, float]] = {}
        self.rays: dict[RayId, Ray] = {}
        self.hypotheses: dict[str, Hypothesis] = {}
        self.deltas: dict[RayId, dict[str, set[int]]] = {}

    def _cell(self, index: int) -> dict[RayId, float]:
        if index not in self.cells:
            self.cells[index] = dict(self.base.voxel_rays.get(index, {}))
        return self.cells[index]

    def replace_ray(self, ray: Ray) -> None:
        """Update Added/Removed/Common, replacing rather than counting again."""
        if not np.isfinite(ray.contribution) or not np.isfinite(ray.path).all():
            raise ValueError('Nonfinite ray contribution/path')
        if any(c < 0 or c >= self.base.a.size or not np.isfinite(v) or v <= 0 for c, v in ray.lengths.items()):
            raise ValueError('Invalid ray voxel/length')
        old = self.rays.get(ray.id, self.base.rays.get(ray.id))
        previous = set(old.lengths) if old else set()
        current = set(ray.lengths)
        for cell in previous - current:
            self._cell(cell).pop(ray.id, None)
        for cell in current:
            self._cell(cell)[ray.id] = float(ray.contribution)
        self.rays[ray.id] = ray.copied()
        original = self.base.rays.get(ray.id)
        original_cells = set(original.lengths) if original else set()
        self.deltas[ray.id] = dict(added=current-original_cells, removed=original_cells-current,
                                   common=current & original_cells)

    def overlay_a(self, cells: np.ndarray) -> np.ndarray:
        """Materialize only caller-requested cell values, not the global array."""
        result = self.base.a.ravel()[cells].copy()
        for i, index in enumerate(cells):
            if int(index) in self.cells:
                values = self.cells[int(index)].values()
                result[i] = fsum(values) / len(values) if len(values) else 0.
        return result

    def slowness_values(self, cells: np.ndarray) -> np.ndarray:
        g = self.base.grid
        return g.minimum.ravel()[cells] + (g.maximum-g.minimum).ravel()[cells] * expit(self.overlay_a(cells))

    def changed_cells(self, tolerance: float = 0.) -> np.ndarray:
        ids = np.asarray(list(self.cells), dtype=int)
        if not len(ids):
            return ids
        old = self.base.slowness.ravel()[ids]
        return ids[np.abs(self.slowness_values(ids)-old) > tolerance]

    def commit(self) -> np.ndarray:
        """The only operation allowed to mutate the shared state."""
        if self.base.version != self.base_version:
            raise RuntimeError('Stale trial transaction; committed base changed')
        changed = self.changed_cells()
        b = self.base
        b.version += 1
        for cell, contributions in self.cells.items():
            values = contributions.values(); n = len(values); total = fsum(values)
            b.A.flat[cell] = total
            b.N.flat[cell] = n
            b.a.flat[cell] = total / n if n else 0.
            if n:
                b.voxel_rays[cell] = dict(contributions)
            else:
                b.voxel_rays.pop(cell, None)
            b.cell_version.flat[cell] = b.version
        b.rays.update({rid: ray.copied() for rid, ray in self.rays.items()})
        b.hypotheses.update({eid: h.copied() for eid, h in self.hypotheses.items()})
        return changed
