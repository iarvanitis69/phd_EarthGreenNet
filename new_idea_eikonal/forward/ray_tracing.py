"""Curved downhill characteristics of the numerical T field, with explicit failure.

The final segment inside the source seed neighborhood closes at the virtual
point source. It is not a straight source-to-receiver substitute.
"""
from __future__ import annotations
import itertools
import numpy as np
from eikonal_inversion.solver import interpolation

def value_gradient(times,point,solver):
    """Value and analytic spatial derivative of trilinear T interpolation."""
    q=np.clip((point-solver.origin)/solver.spacing,0,np.asarray(solver.shape)-1)
    base=np.minimum(np.floor(q).astype(int),np.asarray(solver.shape)-2);fraction=q-base
    bits=np.array(list(itertools.product((0,1),repeat=3)))
    values=times[tuple((base+bits).T)];terms=np.where(bits,fraction,1-fraction)
    value=values@np.prod(terms,axis=1);gradient=[]
    for axis in range(3):
        other=[i for i in range(3) if i!=axis]
        gradient.append(values@(np.prod(terms[:,other],axis=1)*np.where(bits[:,axis],1.,-1.))/solver.spacing[axis])
    return float(value),np.asarray(gradient)

def trace(forward,tape,source,receiver,settings: dict,*,times=None) -> np.ndarray:
    """Backtrack all the way to the source; raise on stationary/noncausal paths."""
    solver=forward.solver
    if times is None:times=tape.times if solver.device=='cpu' else tape.times.cpu().numpy()
    source=np.asarray(source,dtype=float);point=np.asarray(receiver,dtype=float).copy();path=[point.copy()]
    h=float(np.min(solver.spacing));step=settings['step_fraction']*h
    radius=settings['source_radius_cells']*float(np.linalg.norm(solver.spacing))
    low=solver.origin;high=low+(np.asarray(solver.shape)-1)*solver.spacing
    for _ in range(settings['max_steps']):
        if np.linalg.norm(point-source)<=radius:
            path.append(source.copy());return np.asarray(path)
        current,gradient=value_gradient(times,point,solver)
        norm=np.linalg.norm(gradient)
        if not np.isfinite(norm) or norm<1e-14:raise RuntimeError('Ray reached a stationary T point outside source seeds')
        accepted=False
        for backtrack in range(settings['backtracks']):
            candidate=np.clip(point-step*(.5**backtrack)*gradient/norm,low,high)
            value,_=value_gradient(times,candidate,solver)
            if value<current-1e-14:
                point=candidate;path.append(point.copy());accepted=True;break
        if not accepted:raise RuntimeError('No downhill ray step; no straight-ray fallback')
    raise RuntimeError('Ray step budget exceeded')

def voxel_lengths(path: np.ndarray,grid):
    """Exact Cartesian voxel crossings for every polyline segment, in km."""
    lengths=np.zeros(grid.shape)
    for start,end in zip(path[:-1],path[1:]):
        delta=end-start;distance=np.linalg.norm(delta)
        if distance==0:continue
        fractions=[0.,1.]
        for axis in range(3):
            if abs(delta[axis])<1e-15:continue
            faces=grid.origin[axis]+np.arange(1,grid.shape[axis])*grid.spacing[axis]
            t=(faces-start[axis])/delta[axis];fractions.extend(t[(t>0)&(t<1)])
        fractions=np.unique(fractions)
        for a,b in zip(fractions[:-1],fractions[1:]):
            xyz=start+.5*(a+b)*delta
            index=np.clip(np.floor((xyz-grid.origin)/grid.spacing).astype(int),0,np.asarray(grid.shape)-1)
            lengths[tuple(index)]+=distance*(b-a)
    return lengths
