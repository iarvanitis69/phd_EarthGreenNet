"""Travel fields by the existing scikit-fmm solver and bent path lengths."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import skfmm

from ..spatial_sensitivity_experiment.compute_kernels import ray_lengths


def first_arrival_field(slowness, dx, source):
    axis = np.arange(len(slowness))*dx
    x,y = np.meshgrid(axis,axis,indexing='ij')
    phi = np.hypot(x-source[0],y-source[1])-dx
    # The same small initialization surface used in the spatial pilot.
    return np.asarray(skfmm.travel_time(phi,1/slowness,dx=dx,order=2)),axis


def ray_matrix(field, axis, dx, source, stations, grid):
    gradient = RegularGridInterpolator((axis,axis),np.stack(np.gradient(field,dx),axis=-1))
    result = []
    step = dx/2
    for station in stations:
        path = [station]
        for _ in range(round(8*axis[-1]/step)):
            x = path[-1]
            if np.linalg.norm(x-source)<2*dx:
                path.append(source)
                break
            grad = gradient(x[None])[0]
            speed = np.linalg.norm(grad)
            if speed < 1e-12:
                raise RuntimeError('zero gradient while backtracking')
            mid = x-step/2*grad/speed
            grad = gradient(mid[None])[0]
            path.append(x-step*grad/np.linalg.norm(grad))
        else:
            raise RuntimeError('bent ray did not reach its source')
        result.append(ray_lengths(path[::-1],grid))
    return np.asarray(result)
