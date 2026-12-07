"""Existing Eikonal travel fields with batched gradient backtracking."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..spatial_sensitivity_experiment.compute_kernels import ray_lengths
from ..wave_kernel_inversion.forward_models import ForwardModels
from ..wave_kernel_inversion.jacobian_eikonal import first_arrival_field


def polyline_lengths(path,grid):
    # A segment whose endpoints occupy the same convex voxel has no face
    # crossing. Use Siddon for the remaining short segments.
    vertices = np.asarray(path)
    shape = np.asarray(grid.shape[:2])
    iq = np.clip(np.floor(vertices/grid.spacing[:2]).astype(int),0,shape-1)
    ids = np.ravel_multi_index(iq.T,tuple(shape))
    segment = np.linalg.norm(np.diff(vertices,axis=0),axis=1)
    same = ids[:-1]==ids[1:]
    result = np.bincount(ids[:-1][same],weights=segment[same],minlength=np.prod(shape))
    for k in np.flatnonzero(~same):
        result += ray_lengths(vertices[k:k+2],grid)
    return result


def bent_rays(field,axis,dx,source,stations,grid):
    gradient = RegularGridInterpolator((axis,axis),np.stack(np.gradient(field,dx),axis=-1))
    points = stations.copy()
    active = np.arange(len(stations))
    paths = [[point.copy()] for point in points]
    step = dx/2
    for _ in range(round(8*axis[-1]/step)):
        active = active[np.linalg.norm(points[active]-source,axis=1)>=2*dx]
        if not len(active):
            return np.asarray([polyline_lengths([*path,source],grid) for path in paths])
        current = points[active]
        first = gradient(current)
        velocity = np.linalg.norm(first,axis=1)
        if np.any(velocity<=1e-12):
            raise RuntimeError('zero gradient during Eikonal backtracking')
        midpoint = current-step/2*first/velocity[:,None]
        second = gradient(midpoint)
        velocity = np.linalg.norm(second,axis=1)
        if np.any(velocity<=1e-12):
            raise RuntimeError('zero midpoint gradient during Eikonal backtracking')
        points[active] = current-step*second/velocity[:,None]
        for j in active:
            paths[j].append(points[j].copy())
    raise RuntimeError('Eikonal path did not reach source')


class RayModels(ForwardModels):
    def __init__(self, propagate, config):
        super().__init__(propagate,config)
        self.eikonal_fields = 0
        self.eikonal_matrices = 0
        self.field_cache = lru_cache(maxsize=96)(self._field)
        self.ray_cache = lru_cache(maxsize=256)(self._rays)

    def _field(self, model_bytes, shape, source):
        model = np.frombuffer(model_bytes,dtype=np.float64).reshape(shape)
        self.eikonal_fields += 1
        return first_arrival_field(self.medium(model),self.dx,np.asarray(source))

    def _rays(self, model_bytes, shape, source):
        field,axis = self.field_cache(model_bytes,shape,source)
        self.eikonal_matrices += 1
        return bent_rays(field,axis,self.dx,np.asarray(source),self.stations,self.grid)

    def eikonal(self, model, source, *, with_rays=True):
        model = np.ascontiguousarray(model,dtype=np.float64)
        key = (model.tobytes(),model.shape,tuple(source))
        field,axis = self.field_cache(*key)
        times = RegularGridInterpolator((axis,axis),field)(self.stations)
        return times,self.ray_cache(*key) if with_rays else None

    def matrix(self, method, model, sources):
        if method=='straight':
            return np.asarray([self.straight(source) for source in sources])
        return np.asarray([self.eikonal(model,source)[1] for source in sources])
