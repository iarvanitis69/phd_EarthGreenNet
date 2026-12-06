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
from .smoothing import settings as smoothing_settings,validate as validate_smoothing,neighbor_table,snapshot,combine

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

    @property
    def weighted_contributions(self) -> dict[int,float]:
        """Length (km) times the ray scalar, never slowness/velocity averaging."""
        return {cell:length*self.contribution for cell,length in self.lengths.items()}


def aggregates(contributions, lengths, mode):
    """Recompute active sums with fsum, avoiding subtraction/cancellation drift."""
    n=len(contributions)
    if not n:return 0,0.,0.,0.
    w=fsum(lengths.values())
    if not np.isfinite(w) or w<=0:raise ValueError('Nonempty ray membership requires positive total length')
    total=(fsum(contributions[rid]*lengths[rid] for rid in contributions)
           if mode=='path_length_weighted' else fsum(contributions.values()))
    return n,w,total,total/(w if mode=='path_length_weighted' else n)


class ModelState:
    """Committed 3-D fields plus sparse reciprocal ray membership."""
    def __init__(self, grid: Grid, config: dict | None = None, *, mode: str | None = None):
        self.grid = grid
        self.mode=mode or (config or {}).get('voxel_averaging',{}).get('mode','arithmetic')
        if self.mode not in ('arithmetic','path_length_weighted'):raise ValueError('Unknown voxel averaging mode')
        self.aggregate_atol=(config or {}).get('voxel_averaging',{}).get('aggregate_atol',1e-12)
        self.smoothing=smoothing_settings(config)
        validate_smoothing(self.smoothing,self.mode)
        self.a = np.zeros(grid.shape)
        self.a_data=np.zeros(grid.shape)
        self.a_neighbors=np.zeros(grid.shape)
        self.ever_traversed=np.zeros(grid.shape,dtype=bool)
        self.A = np.zeros(grid.shape)
        self.W = np.zeros(grid.shape)
        self.N = np.zeros(grid.shape, dtype=np.int64)
        self.version = 0
        self.cell_version = np.zeros(grid.shape, dtype=np.int64)
        self.voxel_rays: dict[int, dict[RayId, float]] = {}
        self.voxel_lengths: dict[int, dict[RayId,float]] = {}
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
        expected = {};expected_lengths={}
        for rid, ray in self.rays.items():
            if rid != ray.id:
                raise ValueError('Ray identity mismatch')
            for cell in ray.lengths:
                expected.setdefault(cell, {})[rid] = ray.contribution
                expected_lengths.setdefault(cell,{})[rid]=ray.lengths[cell]
        if expected != self.voxel_rays or expected_lengths!=self.voxel_lengths:
            raise ValueError('Ray-to-cell membership mismatch')
        raw=np.zeros(self.grid.shape);counts=np.zeros(self.grid.shape,dtype=int)
        for cell in range(self.a.size):
            n,w,total,average=aggregates(expected.get(cell,{}),expected_lengths.get(cell,{}),self.mode)
            raw.flat[cell]=average;counts.flat[cell]=n
            if (self.N.flat[cell]!=n or not np.isclose(self.W.flat[cell],w,rtol=0,atol=self.aggregate_atol)
                    or not np.isclose(self.A.flat[cell],total,rtol=0,atol=self.aggregate_atol)):
                raise ValueError('Active contribution count/sum mismatch')
            if not np.isclose(self.a_data.flat[cell],average,rtol=0,atol=self.aggregate_atol):
                raise ValueError('Active raw-data average mismatch')
        mean,final=snapshot(raw,counts,self.ever_traversed,self.grid.shape,self.smoothing)
        if (not np.allclose(self.a_neighbors,mean,rtol=0,atol=self.aggregate_atol)
                or not np.allclose(self.a,final,rtol=0,atol=self.aggregate_atol)):
            raise ValueError('Simultaneous spatial smoothing mismatch')
        if np.any((counts>0)&~self.ever_traversed):raise ValueError('Active cells must be marked traversed')
        if any(not np.isfinite(a).all() for a in (self.a_data,self.a_neighbors,self.a)):
            raise ValueError('Nonfinite raw or smoothed a field')


class Transaction:
    """Sparse copy-on-write over a fixed committed model revision."""
    def __init__(self, base: ModelState):
        self.base = base
        self.base_version = base.version
        self.cells: dict[int, dict[RayId, float]] = {}
        self.cell_lengths: dict[int,dict[RayId,float]] = {}
        self.rays: dict[RayId, Ray] = {}
        self.hypotheses: dict[str, Hypothesis] = {}
        self.deltas: dict[RayId, dict[str, set[int]]] = {}
        self.length_changes: dict[RayId,dict[int,tuple[float,float]]] = {}
        self.traversed:set[int]=set()
        self._aggregate_cache={}

    def _cell(self, index: int) -> dict[RayId, float]:
        if index not in self.cells:
            self.cells[index] = dict(self.base.voxel_rays.get(index, {}))
            self.cell_lengths[index]=dict(self.base.voxel_lengths.get(index,{}))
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
        self.traversed.update(current)
        for cell in previous|current:self._aggregate_cache.pop(cell,None)
        for cell in previous - current:
            self._cell(cell).pop(ray.id, None)
            self.cell_lengths[cell].pop(ray.id,None)
        for cell in current:
            self._cell(cell)[ray.id] = float(ray.contribution)
            self.cell_lengths[cell][ray.id]=float(ray.lengths[cell])
        self.rays[ray.id] = ray.copied()
        original = self.base.rays.get(ray.id)
        original_cells = set(original.lengths) if original else set()
        self.deltas[ray.id] = dict(added=current-original_cells, removed=original_cells-current,
                                   common=current & original_cells)
        self.length_changes[ray.id]={cell:(original.lengths[cell],ray.lengths[cell])
            for cell in current&original_cells if original.lengths[cell]!=ray.lengths[cell]}

    def raw_values(self,cells):
        cells=np.asarray(cells,dtype=int)
        data=self.base.a_data.ravel()[cells].copy();counts=self.base.N.ravel()[cells].copy()
        for i,index in enumerate(cells):
            index=int(index)
            if index in self.cells:
                if index not in self._aggregate_cache:
                    self._aggregate_cache[index]=aggregates(self.cells[index],self.cell_lengths[index],self.base.mode)
                n,w,total,average=self._aggregate_cache[index];data[i]=average;counts[i]=n
        return data,counts

    def expand_cells(self,cells):
        ids=np.asarray(sorted(set(cells)),dtype=int)
        if not len(ids) or not self.base.smoothing['enabled']:return ids
        neighbors=neighbor_table(self.base.grid.shape)[ids].ravel()
        return np.unique(np.r_[ids,neighbors[neighbors>=0]])

    def affected_cells(self):
        """A data change can alter the final a in the six adjacent cells too."""
        return self.expand_cells(set(self.cells)|self.traversed)

    def overlay_components(self,cells):
        cells=np.asarray(cells,dtype=int)
        data,counts=self.raw_values(cells)
        if not self.base.smoothing['enabled']:return data,np.zeros(len(cells)),data,counts
        table=neighbor_table(self.base.grid.shape)[cells]
        valid=table>=0;safe=np.maximum(table,0)
        unique,inverse=np.unique(safe.ravel(),return_inverse=True)
        other,n=self.raw_values(unique)
        values=other[inverse].reshape(table.shape);n=n[inverse].reshape(table.shape)
        observed=valid&(n>0);number=observed.sum(axis=1)
        total=np.where(observed,values,0.).sum(axis=1)
        mean=np.divide(total,number,out=np.zeros(len(cells)),where=number>0)
        ever=self.base.ever_traversed.ravel()[cells]|np.asarray([int(c) in self.traversed for c in cells],dtype=bool)
        final=combine(data,mean,counts,ever,self.base.smoothing)
        return data,mean,final,counts

    def overlay_a(self,cells):
        """Sparse simultaneous raw-snapshot smoothing, never an in-place sweep."""
        return self.overlay_components(cells)[2]

    def slowness_values(self, cells: np.ndarray) -> np.ndarray:
        g = self.base.grid
        return g.minimum.ravel()[cells] + (g.maximum-g.minimum).ravel()[cells] * expit(self.overlay_a(cells))

    def changed_cells(self, tolerance: float = 0.) -> np.ndarray:
        ids = self.affected_cells()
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
            n,w,total,average=aggregates(contributions,self.cell_lengths[cell],b.mode)
            b.A.flat[cell] = total
            b.W.flat[cell] = w
            b.N.flat[cell] = n
            b.a_data.flat[cell] = average
            if n:
                b.voxel_rays[cell] = dict(contributions)
                b.voxel_lengths[cell]=dict(self.cell_lengths[cell])
            else:
                b.voxel_rays.pop(cell, None)
                b.voxel_lengths.pop(cell,None)
        if self.traversed:b.ever_traversed.ravel()[list(self.traversed)]=True
        # All raw contributions are finalized before the single common
        # neighbor snapshot is evaluated; no newly smoothed value is reused.
        b.a_neighbors,b.a=snapshot(b.a_data,b.N,b.ever_traversed,b.grid.shape,b.smoothing)
        b.cell_version.ravel()[self.affected_cells()]=b.version
        b.rays.update({rid: ray.copied() for rid, ray in self.rays.items()})
        b.hypotheses.update({eid: h.copied() for eid, h in self.hypotheses.items()})
        return changed
