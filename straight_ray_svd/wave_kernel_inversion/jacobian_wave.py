"""Central finite differences in one voxel for all receivers at once."""
import time

import numpy as np


class WaveJacobians:
    def __init__(self, models):
        self.models = models
        self.cache = {}
        self.profiles = []

    def column(self, model, source, voxel, eps, end=None):
        plus,minus = model.copy(),model.copy()
        plus[voxel] *= 1+eps
        minus[voxel] *= 1-eps
        kwargs = dict(end=end)
        return (self.models.wave_p(plus,source,**kwargs)-self.models.wave_p(minus,source,**kwargs))/(2*eps*model[voxel])

    def get(self, model, source):
        key = (np.asarray(model).tobytes(),tuple(source))
        if key not in self.cache:
            start = time.perf_counter()
            count = self.models.wave_count
            wave_seconds = self.models.wave_seconds
            baseline = self.models.wave_p(model,source)
            cap = baseline.max()+.07
            eps = self.models.config['epsilon']
            matrix = np.column_stack([self.column(model,source,j,eps,cap) for j in range(len(model))])
            self.cache[key] = (baseline,matrix)
            shots = self.models.wave_count-count
            print(f'Wave J at ({source[0]:.3f}, {source[1]:.3f}) km: {shots} shots in {time.perf_counter()-start:.1f} s',flush=True)
            self.profiles.append(dict(source_x_km=source[0],source_y_km=source[1],shots=shots,
                                      jacobian_s=time.perf_counter()-start,
                                      mean_wave_s=(self.models.wave_seconds-wave_seconds)/shots,
                                      negative_entries=int((matrix<0).sum())))
        return self.cache[key]
