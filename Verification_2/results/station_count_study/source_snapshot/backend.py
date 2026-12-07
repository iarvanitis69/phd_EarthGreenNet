"""Compiled execution of identical analytic equations; NumPy reference retained."""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import subprocess
import numpy as np

from Verification_1.comparison.lbfgsb import SourceMap
from Verification_1.data import Problem

ROOT=Path(__file__).resolve().parent
_library=None


def library():
    """Content-addressed local C++ compilation, without external dependencies."""
    global _library
    if _library is not None:
        return _library
    source=ROOT/'math.cpp';digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    folder=ROOT/'build';folder.mkdir(exist_ok=True);target=folder/f'math_{digest}.so'
    if not target.exists():
        temporary=target.with_suffix('.tmp.so')
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(temporary)],check=True,capture_output=True)
        temporary.replace(target)
    loaded=ctypes.CDLL(str(target));double=ctypes.POINTER(ctypes.c_double)
    loaded.evaluate.argtypes=[double,ctypes.c_int,ctypes.c_int,ctypes.c_double]+[double]*10+[ctypes.POINTER(ctypes.c_ubyte)]+[double]*4
    loaded.evaluate.restype=ctypes.c_int
    _library=loaded
    return loaded


class Objective:
    """Truth-free masked SSE; shared V and 4*100 independent source coordinates."""
    def __init__(self,problem:Problem,mask:np.ndarray,fixed_velocity:float|None=None):
        self.problem=problem;self.mask=np.ascontiguousarray(mask,dtype=np.uint8)
        self.mapping=SourceMap(problem);self.fixed_velocity=fixed_velocity;self.calls=0
        m=self.mapping
        self.arrays=[np.ascontiguousarray(a,dtype=np.float64) for a in
            (m.centers,m.radius,m.lower,m.upper,m.core,m.time_middle,m.time_half,problem.initial[:,3],
             problem.stations,problem.observed-problem.initial[:,3,None])]
        self.pointers=[a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for a in self.arrays]
        self.mask_pointer=self.mask.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        self.function=library().evaluate
        self.hypotheses=np.empty((len(problem.event_ids),4));self.event_losses=np.empty(len(problem.event_ids))

    def __call__(self,parameters:np.ndarray)->tuple[float,np.ndarray]:
        parameters=np.ascontiguousarray(parameters,dtype=np.float64)
        gradient=np.empty_like(parameters);value=ctypes.c_double();ptr=lambda a:a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        status=self.function(ptr(parameters),len(self.problem.event_ids),len(self.problem.station_ids),
            self.fixed_velocity or -1.,*self.pointers,self.mask_pointer,ctypes.byref(value),ptr(gradient),ptr(self.hypotheses),ptr(self.event_losses))
        self.calls+=1
        if status:
            raise FloatingPointError(f'Analytic objective failed with status {status}')
        return value.value,gradient


def reference(problem:Problem,mask:np.ndarray,parameters:np.ndarray,fixed_velocity:float|None=None):
    """Independent vectorized analytic implementation for equivalence/FD tests."""
    complete=np.r_[parameters,fixed_velocity] if fixed_velocity is not None else parameters
    mapping=SourceMap(problem);h,jac=mapping.decode(complete);v=complete[-1]
    d=h[:,None,:3]-problem.stations[None];distance=np.linalg.norm(d,axis=2)
    residual=((h[:,3]-problem.initial[:,3])[:,None]+distance/v-(problem.observed-problem.initial[:,3,None]))*mask
    physical=2*np.sum(residual[...,None]*d/np.maximum(distance[...,None],1e-14)/v,axis=1)
    gradient=np.empty((len(h),4));gradient[:,:3]=np.einsum('eij,ei->ej',jac,physical)
    gradient[:,3]=2*mapping.time_half*residual.sum(axis=1)
    g=gradient.ravel() if fixed_velocity is not None else np.r_[gradient.ravel(),-2*np.sum(residual*distance)/v**2]
    return float(np.sum(residual**2)),g,h
