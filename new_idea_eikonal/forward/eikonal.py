"""Read-only adapter to the verified Godunov FMM and matched discrete adjoint.

No changes to the existing solver. Cache keys include S and source, not t0.
"""
from __future__ import annotations
from collections import OrderedDict
import hashlib
import time
import numpy as np
from eikonal_inversion.solver import Solver

class SolveBudgetExceeded(RuntimeError):pass

class Forward:
    """Bounded LRU; retain a tape only when its model and source match exactly."""
    def __init__(self, grid, config: dict):
        self.grid=grid;self.config=config
        self.solver=Solver(grid.shape,grid.origin,grid.spacing,config['solver']['refinement'],config['device'])
        self.cache=OrderedDict();self.solves=0;self.hits=0;self.adjoints=0;self.wall_s=0.
        self.limit=None
        if self.solver.estimated_bytes_per_solve*(config['solver']['cache_entries']+1)>config['solver']['max_memory_mb']*1024**2:
            raise MemoryError('Configured source cache exceeds the conservative RAM budget')
        self.gpu=None
        if config['device']=='gpu':
            from .gpu_backend import Backend
            self.gpu=Backend(self.solver,config['solver']['cache_entries'],config['solver']['max_memory_mb'])

    def clear(self) -> None:
        self.cache.clear()
        if self.gpu is not None:self.gpu.clear()

    def field(self, slowness: np.ndarray, source: np.ndarray):
        """One event solve serves all its station predictions."""
        key=hashlib.sha256(np.ascontiguousarray(slowness).tobytes()+np.asarray(source,dtype=float).tobytes()).hexdigest()
        if key in self.cache:
            self.hits+=1;self.cache.move_to_end(key);return self.cache[key]
        if self.limit is not None and self.solves>=self.limit:raise SolveBudgetExceeded('Trial Eikonal solve budget exhausted')
        start=time.perf_counter()
        tape=(self.gpu.solve(slowness,np.asarray(source)) if self.gpu is not None
              else self.solver.solve(slowness,np.asarray(source)))
        self.wall_s+=time.perf_counter()-start;self.solves+=1
        self.cache[key]=tape
        while len(self.cache)>self.config['solver']['cache_entries']:self.cache.popitem(last=False)
        return tape

    def times(self, slowness, source, receivers):
        tape=self.field(slowness,source)
        values=(self.gpu.sample(tape,source,receivers) if self.gpu is not None
                else self.solver.sample(tape,np.asarray(receivers),np.asarray(source)))
        return values,tape

    def backward(self,tape,source,receivers,coefficients):
        self.adjoints+=1
        return (self.gpu.backward(tape,source,receivers,coefficients) if self.gpu is not None
                else self.solver.backward(tape,receivers,np.asarray(source),coefficients))
