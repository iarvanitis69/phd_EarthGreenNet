"""Native batch midpoint tracing with the existing Siddon polyline integrator."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from ..eikonal_envelope_experiment.ray_models import polyline_lengths


def compile_backtracker(directory):
    binary=Path(directory)/'joint_backtrack.so'
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(Path(__file__).with_suffix('.cpp')),
                    '-o',str(binary)],check=True)
    lib=ctypes.CDLL(str(binary))
    d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.trace_paths.argtypes=[d,ctypes.c_int,ctypes.c_double,d,ctypes.c_int,d,ctypes.c_int,d,i]
    lib.trace_paths.restype=ctypes.c_int

    def trace(field,dx,station,sources,grid):
        gradient=np.ascontiguousarray(np.stack(np.gradient(field,dx),axis=-1),dtype=np.float64)
        station=np.ascontiguousarray(station,dtype=np.float64)
        starts=np.ascontiguousarray(sources,dtype=np.float64)
        capacity=8*len(field)
        paths=np.empty((len(starts),capacity,2),dtype=np.float64)
        lengths=np.zeros(len(starts),dtype=np.int32)
        status=lib.trace_paths(gradient,len(field),dx,starts,len(starts),station,capacity,paths,lengths)
        if status:
            raise RuntimeError(f'Eikonal backtrajectory failed at native stage {status}')
        return np.asarray([polyline_lengths(path[:length],grid) for path,length in zip(paths,lengths)])
    return trace
