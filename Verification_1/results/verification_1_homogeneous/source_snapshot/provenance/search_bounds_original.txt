"""One fixed clipped spherical search region and common t0 interval per event."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .hypoinverse import Hypothesis

@dataclass
class SearchRegion:
    center: np.ndarray
    radius: float
    lower: np.ndarray
    upper: np.ndarray
    time_lower: float
    time_upper: float

    def contains(self,h: Hypothesis) -> bool:
        return bool(np.linalg.norm(h.xyz-self.center)<=self.radius+1e-10 and
                    (h.xyz>=self.lower-1e-10).all() and (h.xyz<=self.upper+1e-10).all() and
                    self.time_lower-1e-10<=h.t0<=self.time_upper+1e-10)

    def suggest(self,trial) -> Hypothesis:
        """Four TPE parameters; conditional intervals exclude points outside the sphere."""
        xyz=[];remaining=self.radius**2
        for axis,name in enumerate(('X','Y','Z')):
            reach=np.sqrt(max(0.,remaining))
            low=max(self.lower[axis],self.center[axis]-reach)
            high=min(self.upper[axis],self.center[axis]+reach)
            value=trial.suggest_float(name,float(low),float(high));xyz.append(value)
            remaining-=float(value-self.center[axis])**2
        h=Hypothesis(np.asarray(xyz),trial.suggest_float('t0',self.time_lower,self.time_upper))
        if not self.contains(h):raise RuntimeError('Candidate escaped fixed search sphere')
        return h

def build_region(forward,event,config) -> SearchRegion:
    """Use the recorded source, admitted stations and event-relative origin time."""
    grid=forward.grid;center=event.reference.xyz.copy()
    search = config['search']
    radius = search.get('radius_km')
    if radius is None:
        radius = search['spatial_fraction'] * float(np.linalg.norm(event.receivers - center, axis=1).min())

    time_offsets = search.get('time_offsets_seconds')
    if time_offsets is None:
        dt = search['time_fraction'] * abs(float(event.observed.min()) - event.reference.t0)
        time_offsets = (-dt, dt)
    early, late = time_offsets
    lower=grid.origin.copy();upper=grid.origin+np.asarray(grid.shape)*grid.spacing
    bottom=float(grid.depth.flat[0]+grid.centers[...,2].flat[0])
    lower[2]=max(lower[2],bottom-config['depth_limits_km'][1])
    upper[2]=min(upper[2],bottom-config['depth_limits_km'][0])
    if (not np.isfinite([radius, early, late]).all() or radius < 0
            or not early <= 0 <= late
            or (center < lower).any() or (center > upper).any()):
        raise ValueError('Search requires a nonnegative radius and a time window containing the initial origin')
    return SearchRegion(center, radius, lower, upper, event.reference.t0 + early, event.reference.t0 + late)
