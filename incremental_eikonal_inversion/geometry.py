"""Exact Cartesian intersections of each segment of a curved ray polyline."""
from __future__ import annotations

from math import fsum
import numpy as np


def voxel_lengths(path,grid,settings=None):
    """Sum every visit, conserve polyline length, never use source-receiver distance."""
    settings=settings or {}
    points=np.asarray(path,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('A ray needs at least two finite XYZ polyline points')
    low=grid.origin;high=low+np.asarray(grid.shape)*grid.spacing
    tolerance=settings.get('boundary_atol_km',1e-10)
    if (points<low-tolerance).any() or (points>high+tolerance).any():
        raise ValueError('Ray polyline leaves the voxel grid')
    points=np.clip(points,low,high)
    pieces={};total=[]
    for start,end in zip(points[:-1],points[1:]):
        delta=end-start;distance=float(np.linalg.norm(delta));total.append(distance)
        if distance==0:continue
        cuts=[0.,1.]
        for axis in range(3):
            if delta[axis]==0:continue
            faces=low[axis]+np.arange(1,grid.shape[axis])*grid.spacing[axis]
            t=(faces-start[axis])/delta[axis]
            cuts.extend(t[(t>0)&(t<1)].tolist())
        cuts=np.unique(cuts)
        for a,b in zip(cuts[:-1],cuts[1:]):
            middle=start+(a+b)*.5*delta
            cell=tuple(np.clip(np.floor((middle-low)/grid.spacing).astype(int),0,np.asarray(grid.shape)-1))
            pieces.setdefault(cell,[]).append(distance*float(b-a))
    lengths=np.zeros(grid.shape)
    for cell,values in pieces.items():lengths[cell]=fsum(values)
    if not np.isclose(fsum(lengths.ravel()),fsum(total),
                      rtol=settings.get('length_conservation_rtol',1e-10),
                      atol=settings.get('length_conservation_atol_km',1e-10)):
        raise RuntimeError('Segment/voxel intersections did not conserve curved polyline length')
    return lengths
