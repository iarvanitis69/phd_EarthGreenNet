"""Existing reciprocal Eikonal and native midpoint rays with exact angular moments."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np

from ..joint_hypocenter_sensitivity.backtrack import compile_backtracker
from ..joint_hypocenter_sensitivity.forward import Models


def ray_tracer(directory):
    reference_tracer = compile_backtracker(directory)
    prior = ctypes.CDLL(str(Path(directory)/'joint_backtrack.so'))
    binary=Path(directory)/'scaling_moments.so'
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(Path(__file__).with_name('ray_moments.cpp')),
                    '-o',str(binary)],check=True)
    lib=ctypes.CDLL(str(binary))
    double=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    integer=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    ci,cd=ctypes.c_int,ctypes.c_double
    prior.trace_paths.argtypes=[double,ci,cd,double,ci,double,ci,double,integer]
    prior.trace_paths.restype=ci
    lib.accumulate_moments.argtypes=[double,integer,ci,ci,ci,ci,cd,cd,double]
    lib.accumulate_moments.restype=None

    def trace(field,dx,station,sources,grid):
        gradient=np.ascontiguousarray(np.stack(np.gradient(field,dx),axis=-1),dtype=np.float64)
        source=np.ascontiguousarray(sources,dtype=np.float64)
        receiver=np.ascontiguousarray(station,dtype=np.float64)
        capacity=8*len(field)
        paths=np.empty((len(source),capacity,2))
        lengths=np.zeros(len(source),dtype=np.int32)
        status=prior.trace_paths(gradient,len(field),dx,source,len(source),receiver,capacity,paths,lengths)
        if status:
            raise RuntimeError(f'Eikonal backtrajectory failed at native stage {status}')
        nx,nz=grid.shape[:2]
        if 2*dx>=min(grid.spacing[:2]):
            raise ValueError('ray links must be shorter than a voxel edge')
        moments=np.zeros((len(source),nx*nz,3))
        lib.accumulate_moments(paths,lengths,len(source),capacity,nx,nz,*grid.spacing[:2],moments)
        return moments

    return trace,reference_tracer


class ScalingModels(Models):
    def __init__(self,solver,config,trace):
        super().__init__(solver,config)
        self.trace=trace
        self._geometry=lru_cache(maxsize=3)(self._ray_moments)

    def geometry_moments(self,model,sources):
        return self._geometry(np.ascontiguousarray(model,dtype=np.float64).tobytes(),
                              np.ascontiguousarray(sources,dtype=np.float64).tobytes())

    def _ray_moments(self,encoded,points):
        model=np.frombuffer(encoded,dtype=np.float64)
        sources=np.frombuffer(points,dtype=np.float64).reshape(-1,2)
        fields,_,_=self.receivers(model)
        self.ray_sets+=1
        return np.stack([self.trace(field,self.dx,station,sources,self.grid)
                         for field,station in zip(fields,self.stations)],axis=1)

    def slow_j(self,model,sources):
        return self.geometry_moments(model,sources)[...,0]
