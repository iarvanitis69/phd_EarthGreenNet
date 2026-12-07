"""Wave-generated P observations, acoustic prediction and two ray forwards."""
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..heterogeneous_wave_experiment.wave import Acoustic
from ..spatial_sensitivity_experiment.compute_kernels import geometry, node_model, S_REF
from .jacobian_straight import ray_lengths_for_stations
from .jacobian_eikonal import first_arrival_field, ray_matrix


def first_p(traces, dt, threshold):
    values = abs(np.asarray(traces,dtype=float))
    above = values >= np.asarray(threshold)
    if not above.any(axis=0).all():
        raise ValueError('record ended before first P threshold crossing')
    indices = above.argmax(axis=0)
    stations = np.arange(len(indices))
    left = values[np.maximum(indices-1,0), stations]
    right = values[indices,stations]
    fraction = np.divide(threshold-left,right-left,out=np.zeros_like(left),where=indices>0)
    return (indices+np.where(indices>0,fraction,1.))*dt


class ForwardModels:
    def __init__(self, propagate, config, *, dx=None, dt=None, padding=None):
        self.propagate, self.config = propagate, config
        self.grid = geometry(config)
        self.stations = np.asarray(config['stations_km'],dtype=float)
        self.dx = dx or config['wave_dx_km']
        self.dt = dt or config['wave_dt_s']
        self.padding = config['padding_km'] if padding is None else padding
        self.reference = np.full(np.prod(self.grid.shape),S_REF)
        self.base, self.ids = node_model(config,'homogeneous',self.dx,self.grid)
        self.threshold = None
        self.wave_count = 0
        self.wave_seconds = 0.
        self._straight = {}
        self._batch = {}

    def medium(self, model):
        model = np.asarray(model)
        if model.shape==(len(self.reference),):
            return model[self.ids]
        if model.shape==self.base.shape:
            return model
        raise ValueError('incompatible slowness shape')

    def truth(self, name):
        return node_model(self.config,name,self.dx,self.grid)[0]

    def voxel_means(self, medium):
        idx = self.ids.ravel()
        return np.bincount(idx,weights=medium.ravel())/np.bincount(idx)

    def wave(self, medium, source, *, end=None):
        started = time.perf_counter()
        values = self.medium(medium)
        p = round(self.padding/self.dx)
        wave = Acoustic(self.propagate, values, self.config['frequency_hz'], dx=self.dx, dt=self.dt,
                        stations=self.stations,padding_nodes=p)
        if p:
            exterior = ((1/S_REF)*self.dt/self.dx)**2
            wave.courant[:p] = exterior
            wave.courant[-p:] = exterior
            wave.courant[p:-p,:p] = exterior
            wave.courant[p:-p,-p:] = exterior
        cap = min(self.config['wave_max_s'],end) if end is not None else self.config['wave_max_s']
        count = round(cap/self.dt)
        wave.time, wave.pulse = wave.time[:count],wave.pulse[:count]
        traces = wave.simulate(source)[0]
        self.wave_count += 1
        self.wave_seconds += time.perf_counter()-started
        return traces

    def calibrate(self, sources):
        self.threshold = .01 * np.max([abs(self.wave(self.reference, s)).max(axis=0) for s in sources],axis=0)

    def wave_p(self, model, source, *, end=None):
        return first_p(self.wave(model,source,end=end),self.dt,self.threshold)

    def predict(self, method, model, sources):
        key = (method,np.asarray(model).tobytes(),np.asarray(sources).tobytes())
        if key in self._batch:
            return self._batch[key]
        if method=='wave':
            result = np.asarray([self.wave_p(model,source) for source in sources])
        elif method=='straight':
            result = np.asarray([self.straight(source) @ model for source in sources])
        elif method=='eikonal':
            result = np.asarray([self.eikonal(model,source,with_rays=False)[0] for source in sources])
        else:
            raise ValueError(f'unknown forward {method}')
        self._batch[key] = result
        return result

    def straight(self, source):
        key = tuple(source)
        if key not in self._straight:
            self._straight[key] = ray_lengths_for_stations(source,self.stations,self.grid)
        return self._straight[key]

    def eikonal(self, model, source, *, with_rays=True):
        field, axis = first_arrival_field(self.medium(model),self.dx,source)
        times = RegularGridInterpolator((axis,axis),field)(self.stations)
        matrix = ray_matrix(field,axis,self.dx,source,self.stations,self.grid) if with_rays else None
        return times,matrix
