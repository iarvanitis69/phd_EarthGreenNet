"""Existing acoustic propagation and reciprocal Eikonal fields for relocation."""
from functools import lru_cache
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..eikonal_envelope_experiment.ray_models import bent_rays
from ..heterogeneous_wave_experiment.wave import Acoustic
from ..wave_kernel_inversion.forward_models import ForwardModels,S_REF
from ..wave_kernel_inversion.jacobian_eikonal import first_arrival_field


class Models(ForwardModels):
    def __init__(self,propagate,config,backtracker=None):
        super().__init__(propagate,config)
        self.backtracker = backtracker
        self.fields = 0
        self.ray_sets = 0
        self._receivers = lru_cache(maxsize=10)(self._make_fields)

    def _make_fields(self,encoded,shape):
        model = np.frombuffer(encoded,dtype=np.float64).reshape(shape)
        slow = self.medium(model)
        fields,axis = [],None
        for station in self.stations:
            field,axis = first_arrival_field(slow,self.dx,station)
            # Restore the leading local distance removed by the circular
            # zero-time initialization; constant per receiver at fixed model.
            index = np.rint(station/self.dx).astype(int)
            fields.append(field+self.dx*slow[tuple(index)])
        self.fields += len(fields)
        return fields,axis,RegularGridInterpolator((axis,axis),np.stack(fields,axis=-1))

    def receivers(self,model):
        array = np.ascontiguousarray(model,dtype=np.float64)
        return self._receivers(array.tobytes(),array.shape)

    def times(self,model,sources):
        return self.receivers(model)[2](sources)

    def source_j(self,model,sources,step):
        field = self.receivers(model)[2]
        return np.stack([(field(sources+axis*step)-field(sources-axis*step))/(2*step)
                         for axis in np.eye(2)],axis=-1)

    def slow_j(self,model,sources):
        fields,axis,_ = self.receivers(model)
        self.ray_sets += 1
        if self.backtracker is not None:
            return np.stack([self.backtracker(field,self.dx,station,sources,self.grid)
                             for field,station in zip(fields,self.stations)],axis=1)
        return np.stack([bent_rays(field,axis,self.dx,station,sources,self.grid)
                         for field,station in zip(fields,self.stations)],axis=1)

    def origin_wave(self,model,source,shift):
        """Inject each shifted pulse on the same absolute simulation clock."""
        started = time.perf_counter()
        p = round(self.padding/self.dx)
        wave = Acoustic(self.propagate,self.medium(model),self.config['frequency_hz'],
                        dx=self.dx,dt=self.dt,stations=self.stations,padding_nodes=p)
        exterior = (self.dt/self.dx/S_REF)**2
        if p:
            wave.courant[:p] = exterior
            wave.courant[-p:] = exterior
            wave.courant[p:-p,:p] = exterior
            wave.courant[p:-p,-p:] = exterior
        prefix = round(.25/self.dt)
        samples = round(self.config['wave_max_s']/self.dt)
        offset = prefix+round(shift/self.dt)
        if abs(round(shift/self.dt)*self.dt-shift)>1e-12:
            raise ValueError('origin shifts must be integer multiples of the time step')
        pulse = np.zeros(samples+2*prefix,dtype=np.float32)
        pulse[offset:offset+samples] = wave.pulse[:samples]
        wave.pulse = pulse
        wave.time = self.dt*(np.arange(len(pulse))+1-prefix)
        trace = wave.simulate(source)[0]
        self.wave_count += 1
        self.wave_seconds += time.perf_counter()-started
        return trace[offset:offset+samples]
